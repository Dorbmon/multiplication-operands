"""Last-digit reconstruction from locally estimated operand responses."""
import gzip
import json
import torch
import torch.nn.functional as F
from fixed import PREFIX
from sweep import Model,ROOT,Decoder,independent,DEV_GRID,codebooks,metadata,archive,LAYERS

def masks(a,b):
    u=a[None]==a[:,None]
    r=b[None]==b[:,None]
    indices=[u&~r,r&~u,~(r|u)]
    assert all(not q.diagonal().any() for q in indices)
    assert [int(q.sum()) for q in indices]==[900,900,8100]
    return torch.stack([t.float()/t.sum(1,keepdim=True) for t in indices])

def terms(m,indices,z,y):
    def lookup(t):
        return (indices@t.float()).unbind(0)
    x=m.act_fn(m.gate_proj(z))
    v=m.up_proj(z)
    assert torch.equal(y,m.down_proj(x*v))
    l,r,B=lookup(y[:,2])
    O=l+r-B
    g1,g2,g0=lookup(x[:,2])
    v1,v2,v0=lookup(v[:,2])
    def project(x):return F.linear(x,m.down_proj.weight.float())
    part1=project((g1-g0)*(v2-v0))
    part2=project((g2-g0)*(v1-v0))
    C=part1+part2
    guess=project((g1+g2-g0)*(v1+v2-v0))
    z1,z2,z0=lookup(z[:,2])
    zhat=(z1+z2-z0).to(z.dtype)
    J=y[:,2].float()
    a=J-O
    diag=dict(sq_error=((O+C-J).square().sum()/a.square().sum()).item(),
              alignment=((a*C).sum()/a.square().sum()).item(),
              cosine=F.cosine_similarity(a,C).tolist())
    return dict(original=J,sum=O,mixed=O+C,gate=guess,input=m(zhat).float(),remove=J-C,
             reverse=O-C,left=O+part1,right=O+part2),diag

def build(s,ref):
    u,_=independent(s)
    v=s.bank(DEV_GRID)['v'][:,0].view(-1,9,2,64).float().mean(0)
    f=Decoder(s,DEV_GRID)
    l,v=codebooks(f,s,u,v[None],0,full=True)
    a,b=torch.tensor(ref['cases'],device='cuda').T
    init=f.static['initial'].expand(len(a),-1,-1).clone()
    init[:,2]+=l[a,2]
    init[:,2]+=v[b,2]
    init=init.bfloat16()
    fixed={i:s.layers[i].self_attn.o_proj(f.static['a'+str(i)].bfloat16().expand_as(init).contiguous()) for i in LAYERS[1:]}
    idx=masks(a,b)
    estimates={}
    output=dict(prefix=s.prefix,cases=ref['cases'],diagnostics={},predictions={})
    def run(modified,record=False):
        x=init
        for i in LAYERS:
            layer=s.layers[i]
            if i>16:x=x+fixed[i]
            if i in modified:
                # No native write for this pair is used at these layers.
                y=torch.zeros_like(x)
                y[:,2]=estimates[i][modified[i]].to(x.dtype)
            else:
                z=layer.post_attention_layernorm(x)
                y=layer.mlp(z)
                if record:
                    est,diag=terms(layer.mlp,idx,z,y)
                    estimates[i]=est
                    output['diagnostics'][i]=diag
            x=x+y
        return (f.readout(x[:,2])-15).tolist()
    ids=output['predictions']
    ids['reference']=run({},True)
    assert ids['reference']==ref['original']
    for method in estimates[16]:
        ids[method]=run(dict.fromkeys(LAYERS,method))
        for i in LAYERS:ids[f'{method}_{i}']=run({i:method})
    assert ids['original']==ids['reference']
    for i in LAYERS:
        assert ids[f'original_{i}']==ids['reference']
        for base,other in [('sum','mixed'),('mixed','sum')]:
            ids[f'{base}_with_{i}']=run({j:other if i==j else base for j in LAYERS})
    truth=(a*b%10).tolist()
    for mode in estimates[16]:
        print(mode,*[sum(i==j for i,j in zip(ids[mode+suffix],truth))for suffix in ['']+['_'+str(i) for i in LAYERS]],flush=True)
    return output

@torch.inference_mode()
def main():
    torch.set_float32_matmul_precision('highest')
    ref=json.load(gzip.open(ROOT/'data/fixed.json.gz'))
    out=dict(meta=metadata())
    for label,prefix in [('standard',None),('alternate',PREFIX)]:
        model=Model(prefix=prefix) if prefix else Model()
        out[label]=build(model,ref[label])
        del model
    archive(ROOT/'data/mixed.json.gz',out)
if __name__=='__main__':main()
