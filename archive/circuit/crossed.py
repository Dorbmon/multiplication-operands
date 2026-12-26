"""Cross the multiplier and product's leading digit at a single query."""
import random
import gzip
import json
import numpy as np
import torch
from engine import ROOT, Model,Batch,edit,archive,metadata,PAIR
from grid import DEV,DEMO,chunks
from paths import triple
from channels import class_scores

def design():
    grid=np.load(ROOT/'data'/'representations.npz')
    clean=class_scores(torch.tensor(grid['clean'])).tolist()
    answers={tuple(f):c for f,c in zip(grid['facts'],clean)}
    rng=random.Random(8191)
    pairs=[]
    for n,b,d in triple('test'):
        f,g=n*b//100,n*d//100
        if f==g:continue
        def opt(x,y):
            return [m for m in range(10,100) if m//10 in DEV and m%10!=n%10 and m*x//100==y and
                    m*x not in (n*b,n*d) and answers[m,x]==m*x and (m,x) not in DEMO]
        a,z=opt(d,f),opt(b,g)
        if a and z:pairs.append([n,b,d,rng.choice(a),rng.choice(z)])
    return pairs

def natural(model,facts):
    batch=Batch(model,facts)
    state={}
    def record(b,add):
        if b.i:return
        def store(key,h):
            state[key]=h[:,-1].clone()
        for i in range(16,24):
            add(b.layers[i].mlp,lambda m,a,h,i=i:store('m'+str(i),h))
        add(b.layers[20].mlp.down_proj,lambda m,a:store('z',a[0]),pre=True)
    state['answer']=batch.run(record)
    state['v']=batch.past.layers[16].values[:,:,batch.r].clone()
    return state

def swap(state,site,units):
    def change(batch,add):
        if site in ['7','8','78']:
            batch.value_edge(add,state['v'],tuple(map(int,site)))
        elif site.startswith('z'):
            def replace(m,a):
                z=a[0].clone()
                z[:,-1,units]=state['z'][:,units]
                return (z,)
            add(batch.layers[20].mlp.down_proj,replace,pre=True)
        else:
            def replace(m,a,h):
                out=h.clone()
                out[:,-1]=state[site]
                return out
            add(batch.layers[int(site[1:])].mlp,replace)
    return change

@torch.inference_mode()
def run():
    model=Model()
    ps=design()
    out=dict(meta=metadata(),pairs=ps,baseline={},top={},contrast={})
    channels=json.load(gzip.open(ROOT/'data'/'ranking.json.gz'))['groups']
    for c in chunks(ps,192):
        a=natural(model,[(m,d) for n,b,d,m,z in c])
        z=natural(model,[(x,b) for n,b,d,m,x in c])
        target=natural(model,[(n,d) for n,b,d,m,x in c])
        batch=Batch(model,[(n,b) for n,b,d,m,x in c])
        for key,ids in [('A',a['answer']),('B',z['answer']),('target',target['answer']),('base',batch.run())]:
            out['baseline'].setdefault(key,[]).extend(ids.tolist())
        f,g=torch.tensor([[n*b//100,n*d//100] for n,b,d,_,_ in c],device='cuda').T
        r=torch.arange(len(c),device='cuda')
        def save(name,action):
            ids,logits=batch.run(action,steps=1,log=True)
            out['top'].setdefault(name,[]).extend(ids[:,0].tolist())
            out['contrast'].setdefault(name,[]).extend((logits[r,0,g]-logits[r,0,f]).tolist())
        save('clean',None)
        for donor,state in [('A',a),('B',z)]:
            for site in ['7','8','78']+['m'+str(i) for i in range(16,24)]+['ztop','znorm','zother_norm','zrandom17']:
                save(donor+'_'+site,swap(state,site,channels.get(site[1:])))
        del batch
    archive(ROOT/'data'/'crossed.json.gz',out)
if __name__=='__main__':run()
