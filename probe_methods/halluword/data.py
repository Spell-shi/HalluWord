import hashlib,json
from pathlib import Path
import torch
from torch.utils.data import Dataset

def read(path):
    with Path(path).open(encoding='utf-8') as f:return [json.loads(x) for x in f if x.strip()]
def dump(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def save_lines(path,rs):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8') as f:
        for r in rs:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
def filename(response_id):return hashlib.sha256(response_id.encode()).hexdigest()+'.pt'
def word_tokens(words,offsets):
    result=[]
    for w in words:
        indices=[i for i,(a,b) in enumerate(offsets) if b>a and a<w['end'] and b>w['start']]
        covered={j for i in indices for j in range(max(w['start'],offsets[i][0]),min(w['end'],offsets[i][1]))}
        assert len(covered)==w['end']-w['start'],('Incomplete word alignment',w)
        result.append(indices)
    return result

class Features(Dataset):
    def __init__(self,benchmark,model,cache=None,manifest=None,hal=False):
        self.root=Path(benchmark);self.model=model;self.cache=Path(cache) if cache else None
        self.rows=[r for r in read(self.root/'responses.jsonl') if r['model']==model]
        self.questions={r['question_id']:r for r in read(self.root/'questions.jsonl')}
        self.refs={r['response_id']:r for r in read(manifest)} if manifest else {}
        if manifest:assert all(r['response_id'] in self.refs for r in self.rows)
        self.hal=hal;self.processor=None;self.signature=None
        if hal:
            from methods.hal.model import build_image_processor
            self.processor=build_image_processor()
        assert self.rows,'No responses for requested generator'
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];key=r['response_id'];ref=self.refs.get(key)
        if ref:
            path=Path(ref['path']);z=torch.load(path,map_location='cpu',weights_only=True)
            assert z['model']==r['model'] and z['uid']==r['question_id']
            matches=[s for s in z['samples'] if s['answer']==r['answer'] and s['token_ids']==ref['token_ids']]
            assert len(matches)==1,key
            x=matches[0]['hidden_states'];off=ref['offsets'];ids=ref['token_ids'];layer=ref['layer']
            assert z.get('hidden_state_info',{}).get('layer_number_1based',layer)==layer
        else:
            z=torch.load(self.cache/filename(key),map_location='cpu',weights_only=True)
            assert z['response_id']==key and z['answer']==r['answer'] and z['model']==self.model
            x=z['hidden_states'];off=z['offsets'];ids=z['token_ids'];layer=z['layer']
        assert x.ndim==2 and len(x)==len(ids)==len(off) and torch.isfinite(x).all()
        signature=(layer,x.shape[1])
        if self.signature is None:self.signature=signature
        assert self.signature==signature, 'Mixed hidden-state layers or dimensions'
        ix=word_tokens(r['words'],off);y=torch.full((len(x),),-1,dtype=torch.long)
        words=[]
        for w,t in zip(r['words'],ix):
            assert r['answer'][w['start']:w['end']]==w['text']
            words.append(dict(w,tokens=t))
            if 'label' in w:
                assert w['label'] in (0,1)
                for j in t:y[j]=max(int(y[j]),w['label'])
        out=dict(response_id=key,uid=r['question_id'],model=r['model'],answer=r['answer'],x=x,y=y,words=words,layer=layer)
        if self.hal:
            from PIL import Image
            with Image.open(self.root/self.questions[r['question_id']]['image_path']) as im:
                out['pixels']=self.processor(images=im.convert('RGB'),return_tensors='pt')['pixel_values'][0]
        return out

def collate(rs):
    lengths=torch.tensor([len(r['x']) for r in rs]);D=rs[0]['x'].shape[1]
    x=torch.zeros(len(rs),int(lengths.max()),D);y=torch.full(x.shape[:2],-1,dtype=torch.long)
    for i,r in enumerate(rs):x[i,:lengths[i]]=r['x'].float();y[i,:lengths[i]]=r['y']
    return x,y,lengths,rs

def forward(model,kind,x,lengths,rows):
    if kind=='hal':
        mask=(torch.arange(x.shape[1],device=x.device)[None,:]<lengths.to(x.device)[:,None]).long()
        return model(x,mask,torch.stack([r['pixels'] for r in rows]).to(x.device))
    return model(x,lengths)
