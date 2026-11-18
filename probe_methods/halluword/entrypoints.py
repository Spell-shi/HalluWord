"""Method-specific inference CLI using the shared evaluator."""
import argparse
from pathlib import Path
from .evaluate import main

def run_method(method):
    p=argparse.ArgumentParser(description=method+' word-level hallucination detection')
    for name in ['benchmark','model','output']:p.add_argument('--'+name,required=True)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--features');group.add_argument('--feature-manifest')
    p.add_argument('--checkpoint');p.add_argument('--device',default='cuda:0')
    p.add_argument('--batch-size',type=int,default=64);p.add_argument('--limit',type=int,default=0)
    if method=='omniprobe':p.add_argument('--adapter')
    a=p.parse_args();root=Path(__file__).resolve().parents[1]
    a.expected_method='bigru' if method=='omniprobe' else method
    if method=='omniprobe':
        a.checkpoint=a.checkpoint or str(root/'weights/omniprobe/source.pt')
        if a.model!='llava-v1.5-7b':a.adapter=a.adapter or str(root/'weights/omniprobe'/(a.model+'.pt'))
    else:
        a.checkpoint=a.checkpoint or str(root/'weights'/a.model/(method+'.pt'));a.adapter=None
    main(a)
