"""Counterfactual labels in the folded recipient-independent units computation."""
from pathlib import Path
import sys,gzip,json
import torch
from partitions import partitions
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'circuit'))
from engine import Model,PAIR,archive,metadata
from detached import LAYERS,DEV_GRID
from decoder import Decoder
from units import independent,U_HEADS

def codebooks(f,s,u,r,j,full=False):
    left=sorted({n for n,b in DEV_GRID if full or n%5!=j})
    r0=s.bank([(n,0) for n in left])['v'][:,0].view(-1,2,64).float().mean(0)
    f.table[:,1]=u
    f.table[0,2]=r0
    f.table[1:,2]=r[j]
    v=(f.table-f.const['v'].transpose(0,1)[None]).index_select(2,f.group)
    f.act=torch.einsum('dphk,ohk->dpho',v,f.wo)
    def get(pos,heads):
        h=list(heads)
        return f.static['alpha'][:,h,pos]@f.act[:,pos,h]
    return get(1,U_HEADS),get(2,PAIR)

def approximate(w,ids,method,norm):
    if w.ndim==3:w=w[:,2]
    # [partitions, 5, 2, residual]
    t=w[ids]
    mid=t.mean(2,keepdim=True)
    gamma=(t-mid).mean(1,keepdim=True)
    if method=='fit':pred=mid+gamma
    elif method=='loo':pred=t.flip(2)+2*(gamma*5-(t-mid))/4
    elif method=='mod5':pred=mid.expand_as(t)
    elif method=='mod2':pred=t.mean(1,keepdim=True).expand_as(t)
    else:raise ValueError(method)
    if norm:
        center=w.mean(0)
        pred=center+(pred-center)*(t-center).norm(dim=-1,keepdim=True)/(pred-center).norm(dim=-1,keepdim=True)
    undo=ids.flatten(1).argsort(1)
    cols=pred.flatten(1,2)[torch.arange(len(ids),device=w.device)[:,None],undo]
    variance=((cols-w[None]).square().sum(dim=(1,2))/(w-w.mean(0)).square().sum())
    return cols,variance

def generate(f,u,r):
    n=u.shape[0]
    x=f.static['initial'].expand(n,-1,-1).clone()
    x[:,2]+=u
    x[:,2]+=r
    x=x.bfloat16()
    for i in LAYERS:
        if i>16:x=x+f.model.layers[i].self_attn.o_proj(f.static['a'+str(i)].bfloat16().expand(n,-1,-1).contiguous())
        x=x+f.mlp(i,x)
    return f.readout(x[:,2])-15

@torch.inference_mode()
def main():
    s=Model()
    u,r=independent(s)
    ids=torch.tensor(partitions(),device='cuda')
    ref=json.load(gzip.open(ROOT.parent/'circuit/data/unit_table.json.gz'))['folds']
    output=dict(meta=metadata(),partitions=partitions(),folds={})
    for j in range(5):
        f=Decoder(s,[q for q in DEV_GRID if q[0]%5!=j])
        l,v=codebooks(f,s,u,r,j)
        cases=ref[str(j)]['pairs']
        a,b=torch.tensor(cases,device='cuda').T
        got=generate(f,l[a,2],v[b,2])
        expected=torch.tensor(ref[str(j)]['prediction']['main'],device='cuda')-15
        assert torch.equal(got,expected),(got.tolist(),expected.tolist())
        out=output['folds'][j]=dict(cases=cases,original=got.tolist(),predictions={},geometry={})
        for method in ['fit','loo','norm','mod2','mod5']:
            mode='fit' if method=='norm' else method
            p=ids if method not in ('mod2','mod5') else ids[:1]
            hl,lv=approximate(l,p,mode,method=='norm')
            hr,rv=approximate(v,p,mode,method=='norm')
            out['geometry'][method]=dict(left=lv.tolist(),right=rv.tolist())
            for role in ['left','right','both']:
                lu=hl if role!='right' else l[:,2].expand_as(hl)
                rb=hr if role!='left' else v[:,2].expand_as(hr)
                x=lu[:,a].flatten(0,1)
                y=rb[:,b].flatten(0,1)
                pred=torch.cat([generate(f,a,b) for a,b in zip(x.split(18),y.split(18))])
                out['predictions'][method+'_'+role]=pred.view(len(p),-1).tolist()
        print('fold',j,'peak GiB',torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(ROOT/'data/folds.json.gz',output)
if __name__=='__main__':main()
