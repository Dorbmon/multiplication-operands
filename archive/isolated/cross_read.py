"""Compute the only pre-suffix multiplication involving both requested inputs."""
import torch
import torch.nn.functional as F
from design import ALL, RANKS, arm, grid
def length(x,reference):
    return x*(reference.norm(dim=-1,keepdim=True)/x.norm(dim=-1,keepdim=True).clamp_min(1e-10))
def decompose(variant,bank,mlp):
    assert len(bank['x'])==100
    assert all(len(v)==100 for v in bank.values())
    wl=mlp.down_proj.weight.float()
    z=bank['z'].float()
    h=F.linear(z,mlp.gate_proj.weight.float())
    g=mlp.act_fn(h)
    u=F.linear(z,mlp.up_proj.weight.float())
    a,y=bank['x'].float(),bank['y'].float()
    def W(v):return F.linear(v,wl)
    def limits(q):return q[1:91,None]-q[0],q[None,91:]-q[0]
    ax,bx=limits(a)
    ay,by=limits(y)
    ag,bg=limits(g)
    au,bu=limits(u)
    ah,bh=limits(h)
    x=ax+bx
    write=ay+by
    add=x+write
    left=W(ag*bu)
    right=W(bg*au)
    c=W(ag*bu+bg*au)
    mix=add+c
    # Center across each entire operand domain, without answers.
    center=W((ag-ag.mean(0))*(bu-bu.mean(1))+(bg-bg.mean(1))*(au-au.mean(0)))
    raw=c-c.mean(0)-c.mean(1,keepdim=True)+c.mean((0,1))
    assert torch.allclose(raw,center,atol=3.e-4,rtol=1e-4)
    assert torch.allclose(c,left+right,atol=3.e-4,rtol=1e-4)
    # Conditional activation using preactivations rather than post-SiLU changes.
    local=mlp.act_fn(h[0]+ah+bh)*(u[0]+au+bu)
    pre=x+W(local-g[0]*u[0])
    values=dict(sum=add,mix=mix,center=mix-center,scale=length(mix-center,mix),
               pre=pre,only=write+c)
    num,idx=torch.tensor(grid(),device=z.device).T
    geom={}
    if variant=='pair':
        vals=values
        vals.update(background=torch.zeros_like(x),left=ax+ay,right=bx+by,skip=x,
            pure=center,within=c,minus=add-c,reverse=mix-2*center,match=length(add,mix),
            left_g=add+left,right_g=add+right,rotate=mix-center+center.roll(-1,dims=1))
        # A one-dimensional arithmetic interaction fitted without class labels.
        scalar=torch.tensor(ALL,device=z.device).float()
        scalar=(scalar-scalar.mean(0)).prod(1)
        flat=center.flatten(0,1)
        approx=(scalar[:,None]*(scalar@flat)/scalar.square().sum()).view_as(center)
        vals.update(linear=mix-center+approx,linear_scale=mix-center+length(approx,center))
        xx=flat.double()
        cov=xx@xx.T
        _,e=torch.linalg.eigh(cov)
        e=e.flip(1).contiguous()
        total=xx.square().sum()
        geom['linear']=float(approx.double().square().sum()/total)
        geom['center']=float(center.square().sum()/c.square().sum())
        for k in RANKS:
            first=e[:,:k]
            change=first@(first.T@xx)
            geom[str(k)]=float(change.square().sum()/total)
            change=change.float().view_as(center)
            vals['rank'+str(k)]=mix-center+change
            vals['omit'+str(k)]=mix-change
    assert set(values)==set(arm(variant))-{'joint'}
    out={}
    for name,delta in values.items():
        v=delta.expand_as(x)[num-10,idx-1]
        out[name]=v
    return out,geom
