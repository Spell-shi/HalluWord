"""Distributed word-level SFT and privileged-reference KL distillation."""
import argparse
import contextlib
import csv
import datetime
import json
import math
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from common.data import dump, report
from omnidetect.training.data import read, validate, Responses, ExactSampler, single


def bernoulli_kl(teacher, student):
    t, s = teacher.detach().float(), student.float()
    q = t.sigmoid()
    return q*(torch.nn.functional.logsigmoid(t)-torch.nn.functional.logsigmoid(s)) + \
        (1-q)*(torch.nn.functional.logsigmoid(-t)-torch.nn.functional.logsigmoid(-s))


def choose_threshold(records):
    y = np.array([w['label'] for r in records for w in r['words']])
    p = np.array([w['probability'] for r in records for w in r['words']])
    def f1(t):
        positive = p >= t
        tp = np.sum((y == 1) & positive)
        fp = np.sum((y == 0) & positive)
        fn = np.sum((y == 1) & ~positive)
        return float(2*tp/max(1, 2*tp+fp+fn))
    return max([i/20 for i in range(1, 20)], key=f1)


def main(stage):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).resolve().parents[1]/'configs'/f'{stage}.json'))
    for name in ['train', 'val', 'model-path', 'output']:
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--init-adapter')
    parser.add_argument('--teacher-mode', choices=['frozen', 'online'], default='frozen')
    parser.add_argument('--check-data', action='store_true')
    parser.add_argument('--check-encoding', type=int, default=0)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    assert config['epochs'] > 0 and config['gradient_accumulation_steps'] > 0 and config['eval_steps'] > 0
    assert 0 <= config['warmup_ratio'] < 1 and config['learning_rate'] > 0
    if stage == 'kl' and not args.check_data:
        assert args.init_adapter, 'Specify the SFT adapter with --init-adapter'
    if stage == 'kl':
        config['lora_dropout'] = 0.
    train, val = read(args.train), read(args.val)
    validate(train, val, stage)
    if args.check_data:
        summary = {s: dict(responses=len(rows), questions=len({r['question_id'] for r in rows}),
            words=sum(len(r['words']) for r in rows)) for s, rows in [('train', train), ('val', val)]}
        if args.check_encoding:
            indices = sorted(set(np.linspace(0, len(train)-1, min(args.check_encoding, len(train)), dtype=int)))
            data = Responses([train[i] for i in indices], args.model_path, config, stage == 'kl')
            for i in range(len(data)):
                b = data[i]
                assert len(b['student']['word_positions']) == len(b['row']['words'])
                if stage == 'kl':
                    assert len(b['teacher']['word_positions']) == len(b['row']['words'])
            summary['encoding_checked'] = len(data)
        print(json.dumps(summary, indent=2))
        return

    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    rank, world, local = (int(os.environ.get(k, d)) for k, d in [('RANK', 0), ('WORLD_SIZE', 1), ('LOCAL_RANK', 0)])
    out = Path(args.output)
    assert not out.exists(), 'Use a new output directory'
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    torch.set_num_threads(4)
    random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])
    if world > 1:
        dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=60))
    def barrier():
        if world > 1:
            dist.barrier()
    if rank == 0:
        out.mkdir(parents=True)
        dump(out/'training_config.json', dict(config, stage=stage, teacher_mode=args.teacher_mode,
            model_path=args.model_path, train=args.train, val=args.val, init_adapter=args.init_adapter,
            world_size=world, effective_batch_size=world*config['gradient_accumulation_steps']))
    barrier()
    from omnidetect.training.model import build
    core, inference_config = build(args.model_path, config, device, args.init_adapter)
    if stage == 'kl':
        for module in core.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.
    model = DistributedDataParallel(core, device_ids=[local], broadcast_buffers=False,
        find_unused_parameters=False, gradient_as_bucket_view=True) if world > 1 else core
    teacher_state = {n: p.detach().clone() for n, p in core.named_parameters() if p.requires_grad} \
        if stage == 'kl' and args.teacher_mode == 'frozen' else None
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config['learning_rate'], weight_decay=config['weight_decay'])
    sampler = ExactSampler(len(train), rank, world, config['seed'])
    loader = DataLoader(Responses(train, args.model_path, config, stage == 'kl'), sampler=sampler,
        batch_size=1, collate_fn=single, num_workers=config['num_workers'], pin_memory=True,
        multiprocessing_context='spawn' if config['num_workers'] else None)
    accumulation = config['gradient_accumulation_steps']
    steps_per_epoch = math.ceil(len(loader)/accumulation)
    total = steps_per_epoch*config['epochs']
    warm = max(1, round(total*config['warmup_ratio']))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s:
        (s+1)/warm if s < warm else .5*(1+math.cos(math.pi*min(1, (s-warm)/max(1, total-warm)))))
    def move(batch):
        return {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    def amp():
        return torch.autocast('cuda', dtype=torch.bfloat16)
    step, best, last_eval = 0, -1., -1
    history = []
    started = time.monotonic()

    def evaluate(epoch):
        nonlocal best, last_eval
        if last_eval == step:
            return
        model.eval()
        records = []
        valid = DataLoader(Responses(val[rank::world], args.model_path, config), batch_size=1,
            collate_fn=single, num_workers=0)
        with torch.inference_mode():
            for batch in valid:
                with amp():
                    probabilities = core(**move(batch['student'])).sigmoid().float().cpu().tolist()
                row = batch['row']
                assert len(probabilities) == len(row['words'])
                records.append(dict(response_id=row['response_id'], generator=row['generator'],
                    words=[dict(w, probability=p) for w, p in zip(row['words'], probabilities)]))
        dest = out/'predictions'/f'step{step:06d}'
        dest.mkdir(parents=True, exist_ok=True)
        (dest/f'rank{rank}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records))
        barrier()
        if rank == 0:
            records = [r for k in range(world) for r in read(dest/f'rank{k}.jsonl')]
            assert len(records) == len(val) == len({r['response_id'] for r in records})
            threshold = choose_threshold(records)
            selected = report(records, threshold, True)
            result = dict(step=step, epoch=epoch, elapsed_seconds=time.monotonic()-started,
                fixed=report(records, config['threshold'], True), fixed_050=report(records, .5, True),
                best_threshold=selected)
            if step > 0:
                ck = out/'checkpoints'/f'step{step:06d}'
                core.save_pretrained(ck, safe_serialization=True)
                dump(ck/'config.json', dict(inference_config, threshold=threshold))
                result['checkpoint'] = str(ck.relative_to(out))
                if selected['overall_micro']['F1'] > best:
                    best = selected['overall_micro']['F1']
                    dump(out/'best.json', result)
            history.append(result)
            dump(out/'history.json', history)
            with (out/'curve.csv').open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['step', 'fixed_F1', 'fixed_050_F1', 'best_F1', 'best_threshold', 'AUROC', 'AP'])
                for r in history:
                    m = r['best_threshold']['overall_micro']
                    writer.writerow([r['step'], r['fixed']['overall_micro']['F1'], r['fixed_050']['overall_micro']['F1'], m['F1'], m['threshold'], m['AUROC'], m['AP']])
            print('EVAL', step, selected['overall_micro'], flush=True)
        barrier()
        last_eval = step
        model.train()

    if config['eval_before_training']:
        evaluate(0)
    model.train()
    for epoch in range(config['epochs']):
        sampler.epoch = epoch
        iterator = iter(loader)
        for _ in range(steps_per_epoch):
            window = []
            for _ in range(accumulation):
                try:
                    window.append(next(iterator))
                except StopIteration:
                    break
            count = torch.tensor(sum(len(b['row']['words'])*b['active'] for b in window), device=device, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(count)
            assert count > 0
            optimizer.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=device, dtype=torch.float64)
            for j, batch in enumerate(window):
                if stage == 'kl':
                    model.eval()
                    with torch.no_grad(), amp():
                        inputs = move(batch['teacher'])
                        teacher = torch.func.functional_call(core, teacher_state, (), inputs, strict=False) \
                            if teacher_state is not None else core(**inputs)
                        teacher = teacher.detach()
                    model.train()
                sync = model.no_sync() if world > 1 and j < len(window)-1 else contextlib.nullcontext()
                with sync:
                    with amp():
                        logits = model(**move(batch['student']))
                    if stage == 'sft':
                        labels = torch.tensor([w['label'] for w in batch['row']['words']], device=device, dtype=torch.float32)
                        value = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), labels, reduction='sum')
                    else:
                        value = bernoulli_kl(teacher, logits).sum()
                    value = value*batch['active']
                    loss = value*(world/count.float())
                    assert torch.isfinite(loss), 'Non-finite loss'
                    loss.backward()
                    loss_sum += value.detach().double()
            torch.nn.utils.clip_grad_norm_(parameters, config['max_grad_norm'], error_if_nonfinite=True)
            optimizer.step(); scheduler.step(); step += 1
            if world > 1:
                dist.all_reduce(loss_sum)
            if rank == 0:
                event = dict(step=step, loss=float(loss_sum/count), learning_rate=scheduler.get_last_lr()[0])
                with (out/'loss.jsonl').open('a') as f:
                    f.write(json.dumps(event)+'\n')
                if step % 10 == 0:
                    print('TRAIN', event, flush=True)
            if step % config['eval_steps'] == 0:
                evaluate(epoch+1)
        evaluate(epoch+1)
    barrier()
    if world > 1:
        dist.destroy_process_group()
