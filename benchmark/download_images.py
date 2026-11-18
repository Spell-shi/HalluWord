"""Restore benchmark images from HalluWord Parquet files."""
import argparse
import hashlib
import json
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark', default=str(Path(__file__).resolve().parent))
    p.add_argument('--repo', default='SnowRainsdy/HalluWord')
    p.add_argument('--parquet', nargs='+', help='Local Parquet shards')
    a = p.parse_args()
    from datasets import load_dataset, Image
    root = Path(a.benchmark).resolve()
    with (root/'questions.jsonl').open() as f:
        questions = {r['question_id']: r for r in map(json.loads, f)}
    data = load_dataset('parquet', data_files={'test': a.parquet}, split='test', streaming=True) if a.parquet \
        else load_dataset(a.repo, split='test', streaming=True, token=True)
    data = data.cast_column('image', Image(decode=False))
    seen = set()
    saved = 0
    for row in data:
        uid = row['question_id']
        assert uid in questions and uid not in seen, uid
        q = questions[uid]
        assert row['question'] == q['question'], uid
        raw = row['image']['bytes']
        assert raw, 'The dataset must contain embedded image bytes'
        path = (root/q['image_path']).resolve()
        assert path.is_relative_to(root/'images'), path
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == path.stem, ('Image checksum mismatch', uid)
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix+'.download')
            temporary.write_bytes(raw)
            temporary.replace(path)
            saved += 1
        seen.add(uid)
        if len(seen) % 250 == 0:
            print('Images verified:', len(seen), flush=True)
    assert seen == set(questions), 'Question coverage differs from local annotations'
    print(json.dumps({'verified': len(seen), 'written': saved}))

if __name__ == '__main__':
    main()
