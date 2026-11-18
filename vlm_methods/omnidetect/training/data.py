import json
from pathlib import Path
import torch
from torch.utils.data import Dataset, Sampler
from common.data import image
from omnidetect.shared.encoding import encode
from omnidetect.training.prepare import read

REFERENCE_SUFFIX = '\n\nReference answer(s) to the question:\n'

def validate(train, val, stage):
    for rows in [train, val]:
        assert rows and len(rows) == len({r['response_id'] for r in rows})
        for r in rows:
            assert Path(r['image_path']).is_file(), r['image_path']
            assert r['words'], r['response_id']
            for w in r['words']:
                assert 0 <= w['start'] < w['end'] <= len(r['answer'])
                assert r['answer'][w['start']:w['end']] == w['text']
                assert w['label'] in (0, 1)
    assert not {r['question_id'] for r in train} & {r['question_id'] for r in val}
    if stage == 'kl':
        assert all(r.get('references') for r in train), 'KL training requires question reference answers'

def encode_view(processor, row, picture, max_length, teacher=False):
    view = {k: row[k] for k in ['question', 'answer']}
    view['words'] = [{k: w[k] for k in ['text', 'start', 'end']} for w in row['words']]
    if teacher:
        assert row['references']
        view['question'] += REFERENCE_SUFFIX + json.dumps(row['references'], ensure_ascii=False)
    return encode(processor, view, picture, max_length)

class Responses(Dataset):
    def __init__(self, rows, model_path, config, teacher=False):
        self.rows, self.model_path, self.config, self.teacher = rows, model_path, config, teacher
        self.processor = None
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, item):
        from transformers import AutoProcessor
        if self.processor is None:
            self.processor = AutoProcessor.from_pretrained(self.model_path, local_files_only=True,
                max_pixels=self.config['max_image_pixels'])
        i, active = item if isinstance(item, tuple) else (item, 1)
        row = self.rows[i]
        picture = image(row['image_path'], self.config['max_image_pixels'])
        try:
            s = encode_view(self.processor, row, picture, self.config['max_sequence_length'])
            t = encode_view(self.processor, row, picture, self.config['max_sequence_length'], True) if self.teacher else None
        finally:
            picture.close()
        return dict(student=s, teacher=t, row=row, active=active)

class ExactSampler(Sampler):
    def __init__(self, n, rank, world, seed):
        self.n, self.rank, self.world, self.seed, self.epoch = n, rank, world, seed, 0
    def __len__(self):
        return (self.n+self.world-1)//self.world
    def __iter__(self):
        order = torch.randperm(self.n, generator=torch.Generator().manual_seed(self.seed+self.epoch)).tolist()
        pairs = [(i, 1) for i in order]
        while len(pairs) % self.world:
            pairs.append((order[len(pairs) % self.n], 0))
        return iter(pairs[self.rank::self.world])

def single(items):
    assert len(items) == 1
    return items[0]
