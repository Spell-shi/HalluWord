"""Join question metadata and native word annotations for detector training."""
import argparse
import json
from pathlib import Path
from collections import Counter

def read(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(s) for s in f if s.strip()]

def references(ref):
    if isinstance(ref, str):
        return [ref] if ref.strip() else []
    if not isinstance(ref, dict):
        return []
    values = [ref['answer']] if isinstance(ref.get('answer'), str) and ref['answer'].strip() else ref.get('answers', [])
    return list(dict.fromkeys(v for v in values if isinstance(v, str) and v.strip()))

def collect(root, excluded):
    questions = read(root/'questions.jsonl')
    qmap = {q['question_id']: q for q in questions}
    assert len(qmap) == len(questions), 'Duplicate question ID'
    rows = []
    for r in read(root/'responses.jsonl'):
        if r['model'] in excluded:
            continue
        q = qmap[r['question_id']]
        path = (root/q['image_path']).resolve()
        assert path.is_file(), path
        words = r['words']
        assert words, r['response_id']
        for w in words:
            assert 0 <= w['start'] < w['end'] <= len(r['answer'])
            assert r['answer'][w['start']:w['end']] == w['text']
            assert w['label'] in (0, 1)
        rows.append(dict(response_id=r['response_id'], question_id=r['question_id'],
            generator=r['model'], question=q['question'], answer=r['answer'],
            words=words, image_path=str(path), references=references(q.get('reference_answer'))))
    assert rows and len({r['response_id'] for r in rows}) == len(rows)
    return rows

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--benchmark')
    p.add_argument('--exclude-generators', nargs='*', default=[])
    a = p.parse_args()
    root = Path(a.data_root)
    parts = {s: collect(root/s, set(a.exclude_generators)) for s in ['train', 'val']}
    ids = {s: {r['question_id'] for r in rows} for s, rows in parts.items()}
    assert not ids['train'] & ids['val'], 'Train/validation questions overlap'
    if a.benchmark:
        test = {r['question_id'] for r in read(Path(a.benchmark)/'questions.jsonl')}
        assert not (ids['train'] | ids['val']) & test, 'Benchmark questions overlap with train/validation'
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for split, rows in parts.items():
        (out/f'{split}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))
        summary[split] = dict(questions=len(ids[split]), responses=len(rows),
            words=sum(len(r['words']) for r in rows),
            without_reference=sum(not r['references'] for r in rows),
            generators=dict(Counter(r['generator'] for r in rows)))
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
