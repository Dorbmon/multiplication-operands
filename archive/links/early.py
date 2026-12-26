"""Reconstruct the value projected at R with one digit and frozen MLPs only."""
import time,sys,gzip,json
from pathlib import Path
import torch
from early_plan import layers,select
from bounded import ROOT,Model,archive,metadata,codebook,NEW,triple,chunks,references,ALL_M,controlled,communication,LATE
from engine import hooks
from grid import DEV
from gain_plan import choose
from scalar_path import trials
FACTS=[(n,d)for n in range(10,100)if n//10 in DEV and n!=23 for d in range(1,10)]
NUM=256

def development(s):
    d={}
    with hooks()as add:
        def save(k,h):d[k]=h[:,-2].float().mean(0).bfloat16()
        for i,layer in enumerate(s.layers[:16]):
            add(layer.mlp,lambda m,a,h,i=i:save('m'+str(i),h))
            add(layer.self_attn.o_proj,lambda m,a,h,i=i:save('a'+str(i),h))
        def keep(m,a,h):d['v']=h[:,-2].reshape(29,9,2,64).float().mean(0)
        add(s.layers[16].self_attn.v_proj,keep)
        s.m.model(s.encode(FACTS),use_cache=False)
    return d

def live(s,d,mask):
    with hooks()as add:
        def fix(i,h):
            z=h.clone()
            z[:,-2]=d['m'+str(i)]
            return z
        for i in range(16):
            if mask>>i&1==0:add(s.layers[i].mlp,lambda m,a,h,i=i:fix(i,h))
        y=s.bank(FACTS)['v']
    return y[:,0].reshape(29,9,2,64).float().mean(0)

def exhaustive(s,d):
    emb=s.m.model.embed_tokens(torch.arange(16,25,device='cuda'))
    def read(t):
        l=s.layers[16]
        return l.self_attn.v_proj(l.input_layernorm(t)).float().reshape(-1,9,2,64)
    def make(indices):
        x=emb[None].expand(len(indices),-1,-1)
        for i,l in enumerate(s.layers[:16]):
            x=x+d['a'+str(i)]
            y=l.mlp(l.post_attention_layernorm(x))
            x=x+torch.where(((indices>>i)&1).bool()[:,None,None],y,d['m'+str(i)])
        return x
    want=d['v'][:,1,:]
    denom=(want-want.mean(0)).square().sum()
    def score(y):return (y[:,:,1]-want).square().sum((1,2))/denom
    all_errors=[]
    for j in range(0,1<<16,NUM):
        y=read(make(torch.arange(j,j+NUM,device='cuda')))
        all_errors.append(score(y))
        if j%(NUM*32)==0:print('mask',j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    errors=torch.cat(all_errors)
    choice=select(errors.tolist())
    print(choice,flush=True)
    chosen=choice['chosen']
    complement=65535-chosen
    indices=list(choice['best'].values())+[complement]
    x=make(torch.tensor(indices+[0]*(NUM-len(indices)),device='cuda'))
    y=read(x)
    assert torch.equal(score(y)[:len(indices)],errors[indices])
    code={f'best{i}':y[i].clone()for i in range(17)}
    a=chosen.bit_count()
    code['selected']=code[f'best{a}']
    code['complement']=y[17].clone()
    code['no_skip']=read((x.float()-emb.float()+emb.float().mean(0)).bfloat16())[a]
    code['raw']=read(emb[None].expand(NUM,-1,-1))[0]
    code['native']=d['v']
    code['live_keep']=live(s,d,chosen)
    code['live_drop']=live(s,d,complement)
    code['live_zero']=live(s,d,0)
    code['wrong']=code['selected'].roll(-3,0)
    code['development']=codebook(s)
    out=dict(errors=errors.tolist(),choice=choice,constants={k:v.float().tolist()for k,v in d.items()if k!='v'},
             tables={k:v[:,1].tolist()for k,v in code.items()},batch=NUM,facts=FACTS)
    return out,code

def predicted(b,book,part,gain,full):
    which=[d-1 for _,_,d in part]
    for key,values in book.items():
        if key.startswith('best')and not full and key not in ('best0','best16'):continue
        yield key,controlled(b,values[which],None)
    for k,y in trials(b,book['selected'],part,gain):
        if k in ('original','gain','gain_without20','mean','boost'):yield 'restricted_'+k,y

@torch.inference_mode()
def run():
    s=Model()
    d=development(s)
    gain=choose(json.load(gzip.open(ROOT/'data/gain.json.gz'))['dev'])
    out,book=exhaustive(s,d)
    out['meta']=metadata()
    out['gain']=gain
    cases=triple('test')
    out['pairs']=cases
    for label in ['original','new']:
        if label=='new':
            del s
            s=Model(NEW)
        ids=out[label]=dict(prefix=s.prefix,ids={})
        def record(k,z):ids['ids'].setdefault(k,[]).extend(z.tolist())
        ref=json.load(gzip.open(ROOT/'data'/f'bounded_{label}.json.gz'))
        for j,c in enumerate(chunks(cases,240)):
            t,_,b=references(s,c)
            record('target',t)
            record('clean',b.run()[:len(c)])
            for k,v in predicted(b,book,c,gain,label=='original'):record(k,v)
            del b
            print(label,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        for k,h in [('clean','clean'),('target','target'),('development','unrestricted')]:
            assert ids['ids'][k]==ref['ids'][h]
        archive(ROOT/'data/early.json.gz',out)
if __name__=='__main__':run()
