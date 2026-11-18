import hashlib,json,math
from pathlib import Path
from PIL import Image

def read(path):
    with Path(path).open(encoding='utf-8') as f:return [json.loads(line) for line in f if line.strip()]
def dump(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def save(path,rows):
    with Path(path).open('w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
def answer_hash(answer):return hashlib.sha256(answer.encode()).hexdigest()
def dataset(root,generator=None,limit=0,ids=None):
    root=Path(root);questions={r['question_id']:r for r in read(root/'questions.jsonl')}
    selected=set(json.loads(Path(ids).read_text())) if ids else None
    inputs=[];gold={}
    for r in read(root/'responses.jsonl'):
        if generator and r['model']!=generator:continue
        if selected is not None and r['response_id'] not in selected:continue
        q=questions[r['question_id']]
        # Explicit allowlists: neither reference answers nor word labels enter model input.
        words=[{k:w[k] for k in ['text','start','end']} for w in r['words']]
        for w in words:assert r['answer'][w['start']:w['end']]==w['text']
        inputs.append(dict(response_id=r['response_id'],question_id=r['question_id'],generator=r['model'],image_path=str((root/q['image_path']).resolve()),question=q['question'],answer=r['answer'],words=words))
        gold[r['response_id']]=r['words']
    assert inputs and len({r['response_id'] for r in inputs})==len(inputs)
    if selected is not None:assert {r['response_id'] for r in inputs}==selected
    if limit:inputs=inputs[:limit];gold={r['response_id']:gold[r['response_id']] for r in inputs}
    return inputs,gold

def image(path,max_pixels=1048576):
    with Image.open(path) as im:im=im.convert('RGB')
    if im.width*im.height>max_pixels:
        ratio=math.sqrt(max_pixels/(im.width*im.height))
        im=im.resize((max(1,int(im.width*ratio)),max(1,int(im.height*ratio))),Image.Resampling.LANCZOS)
    return im

def report(records,threshold,continuous):
    from .metrics import score
    def compute(rr):
        m=score(rr,threshold)
        if not continuous:m['AUROC']=None;m['AP']=None
        return m
    by={g:compute([r for r in records if r['generator']==g]) for g in sorted({r['generator'] for r in records})}
    return dict(overall_micro=compute(records),by_generator=by,macro_F1=sum(x['F1'] for x in by.values())/len(by),continuous_scores=continuous)
