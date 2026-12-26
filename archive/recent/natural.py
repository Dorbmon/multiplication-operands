"""Can the MLP weights predict an absent corner from three ordinary inputs?"""
import sys
import time
import torch
import torch.nn.functional as F
import numpy as np
from short_sequence import followup_model
from runtime import archive,DATA
from panel import DEV, directions
from scoring import Scores,load
from interchange import hooks

def grid():
    return [(n,b) for n in range(10,100) for b in range(1,10)]

def run_grid(s,parts,bs=90):
    data={i:[] for i in parts}
    first=[]
    third=[]
    for j in range(0,len(grid()),bs):
        facts=grid()[j:j+bs]
        x=s.batch(facts,[12]*len(facts))
        with hooks() as add:
            for i in parts:
                def collect(m,a,i=i):data[i].append(a[0][:,[s.e,s.e+2]].clone())
                add(s.layers[i].mlp,collect,pre=True)
            h=s.m.model(x,use_cache=False).last_hidden_state
            for dest,t in [(first,s.e),(third,s.e+2)]:
                dest.extend(s.m.lm_head(h[:,t].contiguous()).argmax(-1).tolist())
    print('collected',len(first),time.ctime())
    return {k:torch.cat(v) for k,v in data.items()},first,third

def projections(layer,h,read):
    def forward(x):return F.linear(h.float(),x.weight.float())
    f=layer.mlp
    g=f.act_fn(forward(f.gate_proj))
    v=forward(f.up_proj)
    w=read@f.down_proj.weight.float()
    return g,v,w

def direct(g,v,w):
    rows=torch.tensor([a[:4] for a in directions()],device='cuda')
    n,b,m,d=rows.T
    index=torch.stack([(n-10)*9+b-1,(m-10)*9+b-1,(n-10)*9+d-1],1)
    out={'cross':[],'add':[],'native':[],'mix':[]}
    for ids in index.split(256):
        b0,l,r=g[ids].unbind(1)
        v0,x,y=v[ids].unbind(1)
        prod=(l-b0)*(y-v0)+(r-b0)*(x-v0)
        additive=l*x+r*y-b0*v0
        mix=(l+r-b0)*(x+y-v0)
        assert torch.allclose(additive+prod,mix,atol=1e-4,rtol=1e-4)
        for key,z in [('cross',prod),('add',additive),('mix',mix)]:out[key].append(F.linear(z,w))
    out['native']=[F.linear(g*v,w)[(m-10)*9+d-1]]
    return {k:torch.cat(vals) for k,vals in out.items()}

def marginal(g,v,w,unit=False):
    # Explicit zero weights on excluded cells, including the entire requested
    # pair across left tens in the unit diagnostic.
    size=g.size(-1)
    z=torch.stack([g,v,g*v],-1).view(90,9,size*3)
    n=torch.arange(10,100,device='cuda')
    fit=((n//10==2)|(n//10==5)|(n//10==8))&(n!=23)
    def project(mask):
        a=mask.float()
        return torch.einsum('ij,jbc->ibc',a/a.sum(1,keepdim=True),z)
    if unit:
        u=torch.arange(10,device='cuda')
        own=(u[:,None]==n[None]%10)
        x=project(own&fit)
        rest=project((~own)&fit)
    else:
        test=((n//10!=2)&(n//10!=5)&(n//10!=8))&(n!=67)
        x=z[test]
        rest=z[fit].mean(0)[None]
    drop=(1-torch.eye(9,device='cuda'))/8
    # Existing raw writes, row, column, and grand means excluding the
    # relevant multiplier in row and grand means.
    a=torch.einsum('ij,ajc->aic',drop,x)
    b=torch.einsum('ij,ajc->aic',drop,rest)
    approx=(a+rest-b).view(-1,9,size,3)
    native=F.linear(x.view(-1,9,size,3)[:,:,:,2],w)
    pred={'native':native,'mix':F.linear(approx[:,:,:,0]*approx[:,:,:,1],w),'add':F.linear(approx[:,:,:,2],w)}
    if unit:
        pred['native_each']=F.linear(z[fit].view(-1,9,size,3)[:,:,:,2],w)
    return pred

@torch.inference_mode()
def main(key,bs):
    assert key in ['q25','q35s','q35m','q35b']
    torch.set_float32_matmul_precision('highest')
    s=followup_model(key)
    assert all(next(l.parameters()).is_cuda for l in s.layers)
    dev=Scores(load(key+'_dev'))
    site=dev.select()['full']
    layers=range(site,len(s.layers))
    z,first,third=run_grid(s,layers,bs)
    norm=s.m.model.norm
    gain=norm(torch.ones_like(norm.weight)[None]).float()[0]
    read=s.m.lm_head.weight[s.digits].float()*gain
    outputs={}
    for i in layers:
        g,v,w=projections(s.layers[i],z[i],read)
        for name,data in [('direct',direct(g[:,0],v[:,0],w)),
                          ('lead',marginal(g[:,0],v[:,0],w)),
                          ('units',marginal(g[:,1],v[:,1],w,True))]:
            for key2,val in data.items():
                # Only retain the two independent terms of the direct
                # calculation. The sum is verified against the factorization.
                if name=='direct' and key2=='mix':
                    assert torch.allclose(val,data['cross']+data['add'],rtol=1e-3,atol=.001)
                    continue
                outputs[f'{i}_{name}_{key2}']=val.cpu().numpy()
        print(i,time.ctime(),flush=True)
    np.savez_compressed(DATA/(key+'_ordinary.npz'),**outputs)
    archive(key+'_ordinary',dict(meta=s.meta(),first=first,third=third,site=site,bs=bs,facts=grid(),prefix=[1,2]))

if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
