"""Matched perturbations and direct readout contrasts for gated MLP interactions."""
import sys
import time
import torch
import torch.nn.functional as F
from interactions import Capture
from short_sequence import followup_model
from runtime import archive
from panel import rectangles
from scoring import load,Scores,rank_heads

def products(mlp,z):
    assert getattr(mlp.gate_proj,'bias',None) is None
    z=z[:3].float()
    g=mlp.act_fn(F.linear(z,mlp.gate_proj.weight.float()))
    u=F.linear(z,mlp.up_proj.weight.float())
    return (g[1]-g[0])*(u[2]-u[0]),(g[2]-g[0])*(u[1]-u[0])

def match(x,desired):
    return x*(desired.norm(dim=-1,keepdim=True)/x.norm(dim=-1,keepdim=True).clamp_min(1e-20))

def sign_noise(c,w,cross,gen):
    sign=torch.randint(0,2,c.shape,device=c.device,generator=gen).float()*2-1
    return match(F.linear(c*sign,w),cross)

class Controls(Capture):
    def __init__(self,s,site):
        super().__init__(s,site)
        self.gen=torch.Generator(device='cuda').manual_seed(209)
        norm=s.m.model.norm
        gain=norm(torch.ones_like(norm.weight)[None]).float()[0]
        self.readout=s.m.lm_head.weight[s.digits].float()*gain

    def variants(self,i,fields):
        q=fields[i]
        m=self.s.layers[i].mlp
        w=m.down_proj.weight.float()
        lr,rl=products(m,q['z'])
        right,left=F.linear(lr,w),F.linear(rl,w)
        c=F.linear(lr+rl,w)
        base,_,_,joint=q['y'].float()
        change=joint-base
        keep=base+match(change-c,change)
        scramble=sign_noise(lr+rl,w,c,self.gen)
        other=match(c.roll(1,0),c)
        noise=match(torch.randn(c.shape,device='cuda',generator=self.gen),c)
        variants={'same':joint,'no_cross':joint-c,'no_left_gate':joint-right,'no_right_gate':joint-left,
                'matched':keep,'scramble':joint-scramble,'permuted':joint-other,'random':joint-noise}
        def length(x):return x.norm(dim=-1)
        metrics={k:length(x) for k,x in [('change',change),('cross',c),('scramble',scramble),
                 ('random',noise),('permuted',other),('matched',keep-base),('left_gate',right),('right_gate',left)]}
        for k,x in [('cross',c),('scramble',scramble),('left_gate',right),('right_gate',left)]:
            metrics['cos_'+k]=F.cosine_similarity(x[:,:3],self.diag,dim=-1)
        return variants,metrics

    def run(self,part):
        y=torch.tensor([[n*b,m*b,n*d,m*d] for n,b,m,d in part],device='cuda')
        d=y[:,:,None]//torch.tensor([100,10,1],device='cuda')%10
        v=self.readout[d]
        self.diag=v[:,3]-v[:,2]-v[:,1]+v[:,0]
        return super().run(part)

@torch.inference_mode()
def main(key,bs):
    torch.set_float32_matmul_precision('highest')
    assert key in ['q25','q35s','q35m','q35b']
    s=followup_model(key)
    assert all(next(l.parameters()).is_cuda for l in s.layers)
    dev=Scores(load(key+'_dev'))
    i=dev.select()['full']
    choice=rank_heads(dev,Scores(load(key+'_heads')))[i]
    g=Controls(s,i)
    cases=rectangles()
    result=dict(meta=s.meta(),cases=cases,bs=bs,site=i,choice=choice,ids={},stats={})
    for j in range(0,len(cases),bs):
        ids,stats=g.run(cases[j:j+bs])
        for label,vals in [('ids',ids),('stats',stats)]:
            for k,v in vals.items():result[label].setdefault(k,[]).extend(v.tolist())
        print(key,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(key+'_bilinear',result)

if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
