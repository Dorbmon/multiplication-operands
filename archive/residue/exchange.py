"""Exchange parity and residue of a single operand in an intact last query."""
import torch
from partitions import panel
from sweep import Model,PAIR,ROOT,archive,metadata,independent,U_HEADS,DEV_GRID
from engine import Batch
from grid import chunks

def tables(s):
    u,_=independent(s)
    left=sorted({n for n,b in DEV_GRID})
    r=s.bank([(n,b) for n in left for b in range(10)])['v'][:,0].view(len(left),10,2,64).float().mean(0)
    return {'left':u,'right':r}

def parts(v,c,d):
    a=v.reshape(5,2,2,64).mean(0)
    b=v.reshape(2,5,2,64).mean(0)
    p=a[d%2]-a[c%2]
    r=b[d%5]-b[c%5]
    inter=(v[d]-v[c])-p-r
    # Average the parity effect over the three pairs touching neither
    # the source nor destination digit. The orientation follows parity.
    even=torch.arange(0,10,2,device='cuda')
    odd=(even+5)%10
    use=(even[None]%5!=c[:,None]%5)&(even[None]%5!=d[:,None]%5)
    assert torch.all(use.sum(1)==3)
    delta=(torch.einsum('nb,bhd->nhd',use.float(),v[odd]-v[even])/3)
    parity_held=delta*(2*(d%2)-1)[:,None,None]
    # Infer the residue contrast solely from the opposite parity copy
    # at the source and destination residues, removing the mean parity shift.
    residue_held=v[(d+5)%10]-v[(c+5)%10]+parity_held
    return p,r,inter,parity_held,residue_held

def run(s,cases,side,v,hybrid=False):
    right=side=='right'
    off=0 if right else -2
    heads=PAIR if right else U_HEADS
    n,b,m,d=torch.tensor(cases,device='cuda').T
    q,z=(b,d) if right else (n%10,m%10)
    assert ((q%2!=z%2)&(q%5!=z%5)).all()
    p,r,h,ph,rh=parts(v,q,z)
    wrong=z+2
    wrong=torch.where(wrong%5==q%5,z+4,wrong)%10
    _,rw,_,_,_=parts(v,q,wrong)
    def match(t,u):return t*u.norm(dim=-1,keepdim=True)/t.norm(dim=-1,keepdim=True).clamp_min(1.e-8)
    target=Batch(s,[(m,d) for n,b,m,d in cases]).run(steps=4)
    batch=Batch(s,[(n,b) for n,b,m,d in cases])
    source=batch.run(steps=4)
    batch.i=2
    stored=batch.past.layers[16].values[:,:,batch.r+off].float().clone()
    assert stored.shape==p.shape
    values={}
    logits={}
    def predict(label,delta,hh=heads):
        def configure(x,add):
            x.value_edge(add,stored+delta,heads=hh,offset=off)
        batch.past.crop(batch.r+3)
        raw=batch.step(source[:,1:2],configure)
        values[label]=raw.argmax(1).tolist()
        logits[label]=raw[:,15:25].float().tolist()
    predict('same',0.)
    assert values['same']==source[:,2].tolist()
    if hybrid:
        parity=v.view(5,2,2,64).mean(0)
        residue=v.view(2,5,2,64).mean(0)
        fit=parity[torch.arange(10)%2]+residue[torch.arange(10)%5]-v.mean(0)
        def omit(t):
            # Four other even/odd pairs specify the parity contrast.
            other=(t+5)%10
            contrast=parity[t%2]-parity[other%2]
            return v[other]+(5*contrast-v[t]+v[other])/4.
        for label,w,shift in [('P',(q+5)%10,p),('F',(z+5)%10,r),('PF',z,p+r)]:
            desired=v[w]-stored
            predict('native_'+label,desired)
            predict('fit_'+label,fit[w]-stored)
            predict('omit_'+label,omit(w)-stored)
            predict('norm_'+label,match(shift,desired))
            predict('reverse_'+label,-match(shift,desired))
        return dict(original=source.tolist(),target=target.tolist(),ids=values,logits=logits)
    for name,y in [('P',p),('F',r),('PF',p+r),('PC',p+h),('FC',r+h),('C',h),
                   ('P_omit',ph),('F_omit',rh),('PF_omit',ph+rh),
                   ('negative',-p),('wrong5',match(rw,r)),('wrong2',match(rw,p)),
                   ('full',v[z]-v[q]),('absolute',v[z]-stored)]:
        predict(name,y)
    for head in heads:
        for name,y in [('P',p),('F',r),('PF',p+r),('full',v[z]-v[q])]:
            predict(f'{name}_{head}',y,(head,))
    return dict(original=source.tolist(),target=target.tolist(),ids=values,logits=logits)

@torch.inference_mode()
def main(hybrid=False):
    s=Model()
    banks=tables(s)
    for side,v in banks.items():
        cases=panel(side)
        pack=dict(cases=cases,side=side,meta=metadata(),bs=120,ids={},logits={},original=[],target=[])
        for j,part in enumerate(chunks(cases,120)):
            results=run(s,part,side,v,hybrid)
            for w in ('ids','logits'):
                for key,y in results[w].items():pack[w].setdefault(key,[]).extend(y)
            for w in ('original','target'):pack[w]+=results[w]
            print(side,j,len(cases),torch.cuda.max_memory_allocated()/2**30,flush=True)
        archive(ROOT/'data'/(side+('_hybrid' if hybrid else '')+'.json.gz'),pack)
if __name__=='__main__':
    import sys
    main('--hybrid' in sys.argv)
