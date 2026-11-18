import math
import torch
SYSTEM='Determine whether each word in the existing answer is supported by the image. Use the question as context.'

def render(processor,row):
    messages=[{'role':'system','content':SYSTEM},{'role':'user','content':[{'type':'image'},{'type':'text','text':'Question:\n'+row['question']}]},{'role':'assistant','content':row['answer']}]
    opts=dict(tokenize=False,add_generation_prompt=False,enable_thinking=False)
    text=processor.apply_chat_template(messages,**opts)
    marker='HALLUWORD_UNIQUE_RESPONSE_BOUNDARY_742923'
    assert marker not in row['question'] and marker not in row['answer']
    messages[-1]={'role':'assistant','content':marker}
    template=processor.apply_chat_template(messages,**opts);assert template.count(marker)==1
    prefix,suffix=template.split(marker);assert text==prefix+row['answer']+suffix
    return text,prefix

def encode(processor,row,image,max_length=8192):
    text,prefix=render(processor,row)
    batch=dict(processor(text=[text],images=[image],return_tensors='pt'))
    grid=batch['image_grid_thw'].tolist();assert len(grid)==1
    n=math.prod(grid[0])//processor.image_processor.merge_size**2
    expanded=text.replace(processor.image_token,processor.image_token*n)
    start=len(prefix.replace(processor.image_token,processor.image_token*n))
    assert expanded[start:start+len(row['answer'])]==row['answer']
    tokens=processor.tokenizer(expanded,return_offsets_mapping=True,add_special_tokens=False)
    assert tokens['input_ids']==batch['input_ids'][0].tolist()
    assert len(tokens['input_ids'])<=max_length,'Sequence too long; no silent truncation'
    positions=[]
    for w in row['words']:
        a,b=start+w['start'],start+w['end']
        ix=[i for i,(x,y) in enumerate(tokens['offset_mapping']) if y>x and x<b and y>a]
        covered={j for i in ix for j in range(max(a,tokens['offset_mapping'][i][0]),min(b,tokens['offset_mapping'][i][1]))}
        assert ix and len(covered)==b-a
        positions.append(ix[-1])
    batch['word_positions']=torch.tensor(positions,dtype=torch.long)
    return batch
