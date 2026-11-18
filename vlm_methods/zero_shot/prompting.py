import json,re
from common.data import answer_hash,read

def numbering(path):
    return {r['response_id']:r for r in read(path)} if path and path.exists() else {}
def numbered_words(row,mapping):
    if row['response_id'] in mapping:
        m=mapping[row['response_id']]
        assert m['answer_sha256']==answer_hash(row['answer'])
        assert m['spans']==[[w['start'],w['end'],w['text']] for w in row['words']]
        ids=m['numbers']
    else:ids=list(range(1,len(row['words'])+1))
    assert len(ids)==len(row['words']) and len(set(ids))==len(ids)
    return [dict(w,id=i) for w,i in zip(row['words'],ids)]
def messages(row,system,words):
    text='ORIGINAL QUESTION:\n'+row['question']+'\n\nORIGINAL ANSWER:\n'+row['answer']+'\n\nNUMBERED WORDS (position and original text):\n'+json.dumps([{'id':w['id'],'text':w['text']} for w in words],ensure_ascii=False)
    return [{'role':'system','content':system},{'role':'user','content':[{'type':'image'},{'type':'text','text':text}]}]
def parse(text,words):
    mode='strict_json'
    try:obj=json.loads(text)
    except ValueError:
        pattern=r'\s*\{\s*"hallucinated_word_ids"\s*:\s*\[\s*(?:\d+\s*(?:,\s*\d+\s*)*)?\]\s*'
        if not re.fullmatch(pattern,text):raise ValueError('Unparseable model output')
        obj=json.loads(text.rstrip()+'}');mode='closed_array_missing_outer_brace'
    assert isinstance(obj,dict) and set(obj)=={'hallucinated_word_ids'}
    ids=obj['hallucinated_word_ids'];allowed={w['id'] for w in words}
    assert isinstance(ids,list) and all(type(i) is int and i in allowed for i in ids),'Invalid word numbers'
    return set(ids),mode
