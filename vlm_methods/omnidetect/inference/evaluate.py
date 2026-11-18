from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import argparse,json
import torch
from common.data import dataset,image,dump,report
from omnidetect.shared.model import load_model
from omnidetect.shared.encoding import encode
ROOT=Path(__file__).resolve().parents[1]

def main(a):
    from transformers import AutoProcessor
    torch.set_num_threads(4);torch.manual_seed(0);torch.backends.cuda.matmul.allow_tf32=False
    config_path=Path(a.config) if a.config else Path(a.weights)/'config.json'
    if not config_path.is_file():
        if a.config: raise FileNotFoundError(config_path)
        config_path=ROOT/'configs/inference.json'
    config=json.loads(config_path.read_text())
    rows,gold=dataset(a.benchmark,a.generator,a.limit,a.ids)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    processor=AutoProcessor.from_pretrained(a.model_path,local_files_only=True,max_pixels=config['max_image_pixels'])
    model=load_model(a.model_path,a.weights,config,a.device)
    records=[]
    with (out/'predictions.jsonl').open('w',encoding='utf-8') as sink:
        for i,row in enumerate(rows):
            im=image(row['image_path'],config['max_image_pixels']);batch=encode(processor,row,im,config['max_sequence_length']);im.close()
            batch={k:v.to(a.device) for k,v in batch.items()}
            with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=str(a.device).startswith('cuda')):
                probability=model(**batch).sigmoid().float().cpu().tolist()
            assert len(probability)==len(row['words'])
            words=[dict(w,probability=p,prediction=int(p>=config['threshold'])) for w,p in zip(gold[row['response_id']],probability)]
            rec=dict(response_id=row['response_id'],generator=row['generator'],words=words);records.append(rec)
            sink.write(json.dumps(rec,ensure_ascii=False)+'\n');sink.flush()
            if i%50==0:print('PROGRESS',i+1,len(rows),flush=True)
    dump(out/'metrics.json',report(records,config['threshold'],True))
    dump(out/'settings.json',dict(detector='OmniDetect-27B',threshold=config['threshold'],reference_answer_used=False,teacher_loaded=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['benchmark','model-path','output']:p.add_argument('--'+n,required=True)
    p.add_argument('--weights',default=str(ROOT/'weights'));p.add_argument('--device',default='cuda:0')
    p.add_argument('--config');p.add_argument('--generator');p.add_argument('--limit',type=int,default=0);p.add_argument('--ids')
    main(p.parse_args())
