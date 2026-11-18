"""Zero-shot word localization, with schema-constrained greedy VLM decoding."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json,hashlib
from common.data import dataset,image,dump,save,report
from zero_shot.prompting import numbering,numbered_words,messages,parse
ROOT=Path(__file__).resolve().parent

def main(a):
    from transformers import AutoProcessor
    from vllm import LLM,SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    config=json.loads((ROOT/'configs'/f'{a.detector}.json').read_text())
    for k in ['tensor_parallel_size','batch_size','gpu_memory_utilization']:
        if getattr(a,k) is not None:config[k]=getattr(a,k)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    rows,gold=dataset(a.benchmark,a.generator,a.limit,a.ids);mapping=numbering(Path(a.numbering))
    system=(ROOT/'prompt.txt').read_text().strip()
    processor=AutoProcessor.from_pretrained(a.model_path,local_files_only=True)
    llm=LLM(model=a.model_path,tensor_parallel_size=config['tensor_parallel_size'],dtype='bfloat16',gpu_memory_utilization=config['gpu_memory_utilization'],max_model_len=config['max_model_len'],max_num_seqs=config['max_num_seqs'],limit_mm_per_prompt={'image':1},enforce_eager=True,seed=config['seed'],disable_log_stats=True,mm_processor_kwargs={'max_pixels':config['max_image_pixels']})
    dump(out/'settings.json',dict(detector=a.detector,**{k:v for k,v in config.items() if k!='detector'},prompt_sha256=hashlib.sha256((ROOT/'prompt.txt').read_bytes()).hexdigest()))
    predictions=[];errors=[]
    with (out/'raw_outputs.jsonl').open('w',encoding='utf-8') as sink:
        for start in range(0,len(rows),config['batch_size']):
            batch=rows[start:start+config['batch_size']];requests=[];params=[];wordlists=[];hashes=[]
            for row in batch:
                words=numbered_words(row,mapping);wordlists.append(words)
                extra={} if config['enable_thinking'] is None else {'enable_thinking':config['enable_thinking']}
                prompt=processor.apply_chat_template(messages(row,system,words),tokenize=False,add_generation_prompt=True,**extra)
                hashes.append(hashlib.sha256(prompt.encode()).hexdigest())
                requests.append(dict(prompt=prompt,multi_modal_data={'image':image(row['image_path'],config['max_image_pixels'])}))
                schema={'type':'object','properties':{'hallucinated_word_ids':{'type':'array','items':{'type':'integer','enum':[w['id'] for w in words]},'maxItems':len(words)}},'required':['hallucinated_word_ids'],'additionalProperties':False}
                params.append(SamplingParams(temperature=0,max_tokens=config['max_tokens'],seed=config['seed'],structured_outputs=StructuredOutputsParams(json=schema)))
            outputs=llm.generate(requests,params,use_tqdm=False);assert len(outputs)==len(batch)
            for row,res,words,ph in zip(batch,outputs,wordlists,hashes):
                result=res.outputs[0];raw=dict(response_id=row['response_id'],raw_output=result.text,finish_reason=result.finish_reason,prompt_sha256=ph)
                try:
                    selected,mode=parse(result.text,words)
                    # Preserve narrow historical recovery only; never infer an incomplete array.
                    raw.update(valid=True,normalization=mode)
                    ww=[]
                    for w,g in zip(words,gold[row['response_id']]):
                        ww.append(dict(g,prediction=int(w['id'] in selected),probability=float(w['id'] in selected)))
                    predictions.append(dict(response_id=row['response_id'],generator=row['generator'],words=ww))
                except (ValueError,AssertionError,TypeError) as e:
                    raw.update(valid=False,error=str(e));errors.append(raw)
                sink.write(json.dumps(raw,ensure_ascii=False)+'\n')
            sink.flush();print('PROGRESS',min(start+len(batch),len(rows)),len(rows),flush=True)
            for req in requests:req['multi_modal_data']['image'].close()
    save(out/'predictions.jsonl',predictions)
    if errors:
        dump(out/'errors.json',errors);raise RuntimeError('Invalid outputs retained; no full-dataset score reported')
    dump(out/'metrics.json',report(predictions,.5,False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['benchmark','model-path','detector','output']:p.add_argument('--'+n,required=True)
    p.add_argument('--generator');p.add_argument('--ids');p.add_argument('--limit',type=int,default=0)
    p.add_argument('--numbering',default=str(ROOT/'word_numbering.jsonl'))
    p.add_argument('--tensor-parallel-size',type=int);p.add_argument('--batch-size',type=int);p.add_argument('--gpu-memory-utilization',type=float)
    main(p.parse_args())
