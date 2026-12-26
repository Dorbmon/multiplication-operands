"""Audit tokenization including the visible numeral and following newline, on CPU."""
import hashlib
import json
import os
import sys
from pathlib import Path
from panel_shift import ROOT,MODELS,DIGIT,OTHER,TASKS,PREFIX,cases,encode,fact

MAP=ROOT/'token_checks.json'

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode('utf-8')).hexdigest()

def inspect(key):
    from tokenizers import Tokenizer
    name,rev={**DIGIT,**OTHER}[key][:2]
    root=Path(os.environ.get('MODEL_'+key.upper(),Path.home()/'.cache'/'huggingface'/'hub'/('models--'+name.replace('/','--'))/'snapshots'/rev))
    if key=='q4':root=root/'tokenizer-compat'
    tok=Tokenizer.from_file(str(root/'tokenizer.json'))
    bos=[2] if key=='g4' else []
    vocab={}
    obj={'name':name,'revision':rev,'bos':bos,'cases':{},'tokens':vocab}
    for task in TASKS:
        examples=encode(key,task,cases(),bos,lambda t:tok.encode(t,add_special_tokens=False).ids)
        for p in examples:
            for f in ('start','target','base','goal'):
                for t in p[f]:
                    if t not in bos and str(t) not in vocab:
                        vocab[str(t)]=tok.decode([t],skip_special_tokens=False)
        obj['cases'][task]=digest(examples)
        verify(key,task,examples,obj)
    return obj

def verify(key,task,examples,obj=None):
    if obj is None:obj=json.loads(MAP.read_text())[key]
    assert (obj['name'],obj['revision'])=={**DIGIT,**OTHER}[key][:2]
    assert digest(examples)==obj['cases'][task]
    assert set(''.join(obj['tokens'].values()))<=set('0123456789*+-=\n')
    assert obj['bos']==([2]if key=='g4'else [])
    def literal(ids):return ''.join(obj['tokens'][str(t)]for t in ids)
    for (n,b,d),p in zip(cases(),examples,strict=True):
        for v,k,t in [(b,'start','base'),(d,'target','goal')]:
            prompt,number=fact(task,n,v)
            assert p[k][:len(obj['bos'])]==obj['bos']
            assert literal(p[k][len(obj['bos']):])==PREFIX+prompt
            assert literal(p[t])==str(number)+'\n'

if __name__=='__main__':
    records={}
    for key in MODELS:
        records[key]=inspect(key)
        print(key,len(records[key]['tokens']),'distinct token IDs',flush=True)
    if '--write'in sys.argv:MAP.write_text(json.dumps(records,sort_keys=True,indent=2)+'\n')
    else:assert json.loads(MAP.read_text())==records
