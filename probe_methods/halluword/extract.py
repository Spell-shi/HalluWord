"""Replay existing responses; never generate or replace an answer."""
import argparse,copy,inspect,json
from pathlib import Path
import torch
from PIL import Image
from .data import read,filename

BODY='Look at the image and answer the question concisely and accurately in one sentence, preferably within 20 words.\nQuestion: '

class Replayer:
    def __init__(self,model_name,path,device):
        self.name=model_name;self.device=device;self.intern=model_name.startswith('InternVL')
        if self.intern:
            from transformers import AutoModel,AutoTokenizer
            self.tokenizer=AutoTokenizer.from_pretrained(path,trust_remote_code=True,use_fast=True,local_files_only=True)
            self.model=AutoModel.from_pretrained(path,torch_dtype=torch.bfloat16,trust_remote_code=True,low_cpu_mem_usage=True,use_flash_attn=False,local_files_only=True).eval().to(device)
            self.model.img_context_token_id=self.tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>')
            self.llm=self.model.language_model;layers=self.llm.model.layers
        else:
            from transformers import AutoProcessor
            self.processor=AutoProcessor.from_pretrained(path,local_files_only=True)
            self.tokenizer=self.processor.tokenizer
            if model_name=='llava-v1.5-7b':
                from transformers import LlavaForConditionalGeneration as Cls
                dtype=torch.float16
            elif model_name=='qwen2.5-vl-3b-instruct':
                from transformers import Qwen2_5_VLForConditionalGeneration as Cls
                dtype=torch.bfloat16
            elif model_name=='GLM-4.6V-Flash':
                from transformers import Glm4vForConditionalGeneration as Cls
                dtype=torch.bfloat16
            elif model_name=='Qwen3.5-4B':
                from transformers import Qwen3_5ForConditionalGeneration as Cls
                dtype=torch.bfloat16
            else:raise ValueError(model_name)
            self.model=Cls.from_pretrained(path,torch_dtype=dtype,local_files_only=True,low_cpu_mem_usage=True).eval().to(device)
            count=self.model.config.text_config.num_hidden_layers
            candidates=[m for n,m in self.model.named_modules() if n.endswith('layers') and isinstance(m,torch.nn.ModuleList) and len(m)==count and 'vision' not in n.lower()]
            assert len(candidates)==1
            layers=candidates[0]
        self.number=len(layers)//2;self.layer=layers[self.number-1];self.model.requires_grad_(False)
    def prompt(self,question):
        body=BODY+question
        if self.intern:
            c=copy.deepcopy(self.model.conv_template);c.system_message=self.model.system_message
            c.append_message(c.roles[0],'<image>\n'+body);c.append_message(c.roles[1],None);return c.get_prompt()
        if self.name=='llava-v1.5-7b':return f'USER: <image>\n{body} ASSISTANT:'
        return self.processor.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':body}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    @torch.inference_mode()
    def replay(self,prompt,image_path,ids):
        captured=[]
        def capture(m,a,o):
            h=o[0] if isinstance(o,tuple) else o
            captured.append(h[0,-len(ids):].detach().half().cpu().contiguous())
        handle=self.layer.register_forward_hook(capture)
        try:
            if self.intern:
                from .image_utils import load_image
                pixels=load_image(str(image_path),input_size=448,max_num=12).to(self.device,torch.bfloat16)
                visual=self.model.extract_feature(pixels)
                assert prompt.count('<image>')==1
                prompt=prompt.replace('<image>','<img>'+'<IMG_CONTEXT>'*(self.model.num_image_token*len(pixels))+'</img>',1)
                enc=self.tokenizer(prompt,return_tensors='pt').to(self.device)
                embeds=self.llm.get_input_embeddings()(enc.input_ids).clone()
                selected=enc.input_ids==self.model.img_context_token_id
                assert int(selected.sum())==visual.shape[0]*visual.shape[1]
                embeds[selected]=visual.reshape(-1,embeds.shape[-1]).to(embeds.dtype)
                tail=self.llm.get_input_embeddings()(torch.tensor([ids],device=self.device))
                embeds=torch.cat([embeds,tail],dim=1)
                self.llm(inputs_embeds=embeds,attention_mask=torch.ones(embeds.shape[:2],dtype=torch.long,device=self.device),use_cache=False,return_dict=True)
            else:
                with Image.open(image_path) as original:im=original.convert('RGB')
                if self.name=='llava-v1.5-7b' and im.width!=im.height:
                    bg=tuple(int(round(x*255)) for x in self.processor.image_processor.image_mean)
                    padded=Image.new('RGB',(max(im.size),)*2,bg);padded.paste(im,((padded.width-im.width)//2,(padded.height-im.height)//2));im=padded
                inputs=dict(self.processor(text=[prompt],images=[im],return_tensors='pt'))
                if self.name=='GLM-4.6V-Flash':inputs.pop('token_type_ids',None)
                tail=torch.tensor([ids],dtype=torch.long)
                inputs['input_ids']=torch.cat([inputs['input_ids'],tail],dim=1)
                inputs['attention_mask']=torch.cat([inputs['attention_mask'],torch.ones_like(tail)],dim=1)
                for n in ['token_type_ids','mm_token_type_ids']:
                    if n in inputs:inputs[n]=torch.cat([inputs[n],torch.zeros_like(tail)],dim=1)
                inputs={k:v.to(self.device,dtype=self.model.dtype if v.is_floating_point() else v.dtype) for k,v in inputs.items()}
                kw=dict(use_cache=False,return_dict=True)
                if 'logits_to_keep' in inspect.signature(self.model.forward).parameters:kw['logits_to_keep']=1
                self.model(**inputs,**kw)
        finally:handle.remove()
        assert len(captured)==1 and len(captured[0])==len(ids) and torch.isfinite(captured[0]).all()
        return captured[0]

def main(a):
    root=Path(a.benchmark);questions={q['question_id']:q for q in read(root/'questions.jsonl')}
    rows=[r for r in read(root/'responses.jsonl') if r['model']==a.response_model]
    rows=rows[a.shard::a.shards]
    if a.limit:rows=rows[:a.limit]
    metadata={r['response_id']:r for r in read(a.replay_inputs)} if a.replay_inputs and not a.source_replay else {}
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    runner=Replayer(a.model,a.model_path,a.device)
    for n,r in enumerate(rows):
        p=out/filename(r['response_id']);q=questions[r['question_id']]
        if p.exists():
            z=torch.load(p,map_location='cpu',weights_only=True)
            assert z['response_id']==r['response_id'] and z['answer']==r['answer'] and z['model']==a.model and z['layer']==runner.number
            continue
        if a.source_replay:
            prefix=' ' if a.model=='llava-v1.5-7b' else ''
            text=prefix+r['answer'];enc=runner.tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
            assert runner.tokenizer.decode(enc['input_ids'],skip_special_tokens=False,clean_up_tokenization_spaces=False)==text
            ids=enc['input_ids'];n=len(r['answer']);shift=len(prefix)
            offsets=[[max(0,min(n,s-shift)),max(0,min(n,e-shift))] for s,e in enc['offset_mapping']]
            if runner.tokenizer.eos_token_id is not None:ids=ids+[runner.tokenizer.eos_token_id];offsets=offsets+[[0,0]]
            prompt=runner.prompt(q['question'])
        else:
            assert r['model']==a.model and r['response_id'] in metadata,'Native extraction requires matching replay metadata'
            m=metadata[r['response_id']];ids=m['token_ids'];offsets=m['offsets'];prompt=m['prompt'];assert m['layer']==runner.number
            assert m['answer_sha256']==__import__('hashlib').sha256(r['answer'].encode()).hexdigest()
        from .data import word_tokens
        word_tokens(r['words'],offsets)
        h=runner.replay(prompt,root/q['image_path'],ids)
        z=dict(response_id=r['response_id'],model=a.model,response_model=r['model'],answer=r['answer'],token_ids=ids,offsets=offsets,hidden_states=h,layer=runner.number)
        tmp=p.with_suffix('.tmp');torch.save(z,tmp);tmp.replace(p)
        if n%50==0:print('EXTRACT',n+1,len(rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['benchmark','model','model-path','response-model','output']:p.add_argument('--'+name,required=True)
    p.add_argument('--replay-inputs',default='assets/replay_inputs.jsonl');p.add_argument('--source-replay',action='store_true')
    p.add_argument('--device',default='cuda:0');p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--limit',type=int,default=0)
    a=p.parse_args();assert 0<=a.shard<a.shards;main(a)
