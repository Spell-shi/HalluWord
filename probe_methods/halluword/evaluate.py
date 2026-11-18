import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from .data import Features,collate,forward,save_lines,dump
from .models import MODELS
from .metrics import score

@torch.inference_mode()
def predict(model,kind,loader,device,pca=None,adapter=None):
    model.eval();records=[]
    for x,y,lengths,rows in loader:
        x=x.to(device)
        if adapter is not None:x=(x-adapter['cq'].to(device))@adapter['W'].to(device)+adapter['cl'].to(device)
        elif pca is not None:x=((x-pca['mu'].to(device))@pca['V'].to(device)).half().float()
        prob=forward(model,kind,x,lengths,rows).softmax(-1)[...,1].cpu()
        for i,r in enumerate(rows):
            words=[dict({k:v for k,v in w.items() if k!='tokens'},probability=float(prob[i,w['tokens']].mean())) for w in r['words']]
            records.append(dict(response_id=r['response_id'],question_id=r['uid'],model=r['model'],words=words))
    return records

def main(a):
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    kind=ck['method'];assert kind in MODELS
    assert getattr(a,'expected_method',kind)==kind,'Checkpoint does not match the chosen method'
    if not a.adapter:assert ck['generator']==a.model,'Use the corresponding generator checkpoint or an OmniProbe adapter'
    dataset=Features(a.benchmark,a.model,a.features,a.feature_manifest,kind=='hal')
    if a.limit:dataset.rows=dataset.rows[:a.limit]
    first=dataset[0];adapter=torch.load(a.adapter,map_location='cpu',weights_only=True) if a.adapter else None
    if adapter:
        assert ck.get('pca') is not None and adapter['source_generator']==ck['generator'] and adapter['target_generator']==a.model
        assert adapter['source_checkpoint_sha256']==__import__('hashlib').sha256(Path(a.checkpoint).read_bytes()).hexdigest()
        assert first['x'].shape[1]==adapter['W'].shape[0]
    else:assert first['x'].shape[1]==(ck['pca']['V'].shape[0] if ck.get('pca') else ck['D'])
    expected_layer=adapter['target_layer'] if adapter else ck['layer'];assert first['layer']==expected_layer
    model=MODELS[kind](ck['D']).to(a.device);model.load_state_dict(ck['state'],strict=True)
    loader=DataLoader(dataset,batch_size=a.batch_size,collate_fn=collate)
    rr=predict(model,kind,loader,a.device,ck.get('pca'),adapter)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    save_lines(out/'predictions.jsonl',rr);metrics=score(rr,ck['threshold']);dump(out/'metrics.json',metrics)
    print(metrics)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['benchmark','model','checkpoint','output']:p.add_argument('--'+n,required=True)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--features');g.add_argument('--feature-manifest')
    p.add_argument('--adapter');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--device',default='cuda:0');p.add_argument('--limit',type=int,default=0)
    main(p.parse_args())
