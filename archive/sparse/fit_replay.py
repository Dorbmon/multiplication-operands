"""Conditioned generation with fixed learned subsets. No optimizer is loaded."""
import hashlib,sys,time
import torch
from sparsity import DATA,ROOT,load,digest,PROMPTS,statistics,batches,rows
from fit_plan import masks,choose,tests
from replay import Model,codebook,metadata,archive,Resume,communication,controlled,LATE,BLOCKS,Batch,masked

def evaluate(s,group,book,bank):
    n=len(group)
    base=[(n,r)for n,r,d in group]
    b=Batch(s,base+base)
    z=book[[d-1 for n,r,d in group]]
    connect=communication('all',step=1)
    def causal(x):
        return controlled(b,z,BLOCKS,attn={22:LATE},stop=connect,stats=masked(x))[:,:4].tolist()
    out=dict(clean=b.run()[:n,:4].tolist(),full=causal(None))
    for k,m in bank.items():out[k]=causal(m)
    del b
    out['target']=Batch(s,[(n,d) for n,r,d in group]).run()[:,:4].tolist()
    return out

@torch.inference_mode()
def main(bs,phases,method='fit'):
    assert method in ('fit','swap')
    fit=load(method)
    rank=load('rank')
    initial=statistics(rank['parts'])['integral']
    bank=masks(fit['masks'],initial)
    h=hashlib.sha256(digest().encode())
    for p in (DATA/(method+'.json.gz'),DATA/'rank.json.gz',ROOT/'fit_plan.py',ROOT/'fit_replay.py'):
        h.update(p.read_bytes())
    s=Model()
    assert metadata()==rank['meta']==fit['meta']
    book=codebook(s)
    for tag in phases:
        split='dev' if tag=='dev'else 'test'
        if tag=='alternate':
            del s
            s=Model(PROMPTS[1])
        assert s.prefix==PROMPTS[int(tag=='alternate')]
        if split=='test':
            selected=choose(load(method+'_dev')['ids'])
            options=tests(bank,selected['chosen'])
        else:
            selected=None
            options=bank
        devices={k:torch.as_tensor(m,device='cuda')for k,m in options.items()}
        info=dict(tag=tag,meta=metadata(),bs=bs,prefix=s.prefix,selection=selected,rows=rows(split))
        out=dict(info,ids={})
        path=Resume('sparse_'+method+'_replay_'+tag,dict(info,sha=h.hexdigest()),[])
        for start,part in batches(split,bs):
            q=path(start,lambda:evaluate(s,part,book,devices))
            for k,y in q.items():out['ids'].setdefault(k,[]).extend(y)
            print(tag,start,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        if split=='dev':
            out['selection']=choose(out['ids'])
            print(out['selection'],flush=True)
        archive(DATA/(method+'_'+tag+'.json.gz'),out)

if __name__=='__main__':main(int(sys.argv[2]),sys.argv[3:],sys.argv[1])
