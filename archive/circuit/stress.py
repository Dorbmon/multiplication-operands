"""Alternative sources of the value code, new demonstrations and new operator spelling."""
import time, gzip, json
import torch
from engine import Model,ROOT,DEFAULT,archive,metadata,PAIR
from grid import chunks
from paths import triple,references,dual
from circuit_test import codebook
from channels import swap

def raw_codes(s,templates):
    codes=[]
    for prefix in templates:
        x=s.t([prefix+str(d) for d in range(1,10)],add_special_tokens=False,return_tensors='pt').input_ids.cuda()
        assert x[:,-1].tolist()==s.digits[1:]
        states=s.m.model(x,use_cache=True).past_key_values
        codes.append(states.layers[16].values[:,:,-1].float())
    return torch.stack(codes).mean(0)

@torch.inference_mode()
def run():
    s=Model()
    mean=codebook(s)
    source={'mean':mean,'digit':raw_codes(s,['']),'label':raw_codes(s,['Digit: ']),
            'left':raw_codes(s,[DEFAULT+str(t) for t in range(1,10)]),
            'single':raw_codes(s,[DEFAULT+str(t)+'*' for t in range(1,10)])}
    templates={'original':(DEFAULT,'*'),'fresh':('52*7=364\n28*3=84\n','*'),
               'times':('52×7=364\n28×3=84\n','×')}
    units=json.load(gzip.open(ROOT/'data'/'ranking.json.gz'))['groups']['top']
    for key,(prefix,op) in templates.items():
        if key!='original':
            del s
            s=Model(prefix,op)
        cases=triple('test')
        out=dict(meta=metadata(),prefix=prefix,operator=op,pairs=cases,arms={})
        for j,c in enumerate(chunks(cases,240)):
            target,v,b=references(s,c)
            def store(k,ids):
                out['arms'].setdefault(k,[]).extend(ids.tolist())
            store('target',target)
            store('clean',dual(b,v,'clean'))
            m=mean[[d-1 for _,_,d in c]]
            store('book',dual(b,m,'edited'))
            if key=='original':
                for name,bank in source.items():
                    for label,pos in [('new',2),('same',1)]:
                        if name=='mean' and pos==2:continue
                        a=bank[[p[pos]-1 for p in c]]
                        store(f'{name}_{label}',dual(b,a,'edited'))
            else:
                store('native',dual(b,v,'edited'))
                store('h7',dual(b,v,'edited',heads=(7,)))
                store('h8',dual(b,v,'edited',heads=(8,)))
                store('block20',dual(b,v,'block'))
                store('only20',dual(b,v,'only'))
                store('direct',dual(b,v,'direct'))
                store('block32',swap(b,v,units,'block'))
                store('keep32',swap(b,v,units,'keep'))
            print(key,j,time.ctime(),flush=True)
            del b
        archive(ROOT/'data'/f'stress_{key}.json.gz',out)
if __name__=='__main__':run()
