"""Save the two single-input tables needed for a direct leading-digit calculation."""
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'isolated'))
from merge import Merges
from design import SITES,grid,BACKGROUNDS,PROMPTS,name,load
from runtime import Model
from repeat import set_prefix
from fixed_input import lookups
from cross_read import decompose
import numpy as np
import torch
import torch.nn.functional as F

def extract(r,tag):
    earlier=load('merge_'+tag)
    s=r.model
    assert earlier['bs']==r.bs and earlier['meta']==s.meta()
    bank=r.trace(r.tables()['mean'])
    layer=r.merge
    b=bank[layer]
    # The constant factor below multiplies every digit score by the same
    # positive scalar. Read the true fixed norm gains directly.
    norm=s.m.model.norm
    gain=norm.weight.float()+(1. if s.key=='q35s'else 0.)
    assert torch.allclose(norm(torch.ones_like(gain)),gain,atol=5.e-6,rtol=1.e-5)
    D=s.m.lm_head.weight[s.digits].double()*gain.double()
    D-=D.mean(0)
    def digit(x):return (x.double()@D.T).float()
    z=b['last'][0].float()
    final=b['x'].float()+b['y'].float()
    result=dict(bias=digit(z),linear=digit(final-final[:1]))
    result.update(digits=torch.tensor(s.digits),read=torch.tensor(r.read),merge=torch.tensor(layer))
    def add(k,v):result[k]=v.detach().cpu().numpy()
    cross={}
    total=0.
    for i in range(r.read,layer+1):
        mlp=s.layers[i].mlp
        table=bank[i]
        x=table['z'].float()
        g=mlp.act_fn(F.linear(x,mlp.gate_proj.weight.float()))
        u=F.linear(x,mlp.up_proj.weight.float())
        g=g[1:]-g[:1]
        u=u[1:]-u[:1]
        coeff=(D@mlp.down_proj.weight.double()).float()
        add('g'+str(i),g)
        add('u'+str(i),u)
        add('w'+str(i),coeff)
        # Independently compare the GPU cross term in score coordinates
        # to the calculation reconstructed from the saved single inputs.
        n,t=r.nums-10,89+r.mult
        c=g[n]*u[t]+u[n]*g[t]
        raw=F.linear(c,mlp.down_proj.weight.float())
        expected=c.double()@coeff.double().T
        assert torch.allclose(expected,raw.double()@D.T,atol=.001,rtol=1e-4)
        add('check'+str(i),digit(raw))
        values,_=decompose('all',table,mlp)
        diff=values['mix']-values['sum']
        assert torch.allclose(diff,raw,atol=.0005,rtol=1e-5)
        total=total+diff
    v=values['sum']+total
    add('sum_check',digit(z+v))
    ref=earlier['runs']['mean'][str(layer)]['through']
    # Compare the whole-vocabulary direct result, including the ten
    # digit logits, to the preceding measurements bit for bit.
    ids=[]
    logits=[]
    for n,part in r.fill(v):
        a,q=r.score((z+part).bfloat16())
        ids.extend(a[:n].tolist())
        logits.extend(q[:n].tolist())
    assert ids==ref['direct']and logits==ref['direct_logits']
    for k,v in list(result.items()):
        if torch.is_tensor(v):add(k,v)
    # Record unrounded float32 values with byte planes together for
    # lossless compression. The reader needs only NumPy.
    out={k:(v.view('u1').reshape(-1,4).T.copy() if v.dtype==np.float32 else v)
         for k,v in result.items()}
    sizes={k+'_shape':np.asarray(v.shape)for k,v in result.items()if v.dtype==np.float32}
    folder=ROOT/'data'
    folder.mkdir(exist_ok=True)
    tmp=folder/(tag+'_tmp.npz')
    np.savez_compressed(tmp,**out,**sizes)
    tmp.replace(folder/(tag+'.npz'))
@torch.inference_mode()
def main(key,bs,tags):
    torch.set_float32_matmul_precision('highest')
    s=Model(key)
    for t in tags or list(PROMPTS):
        set_prefix(s,PROMPTS[t])
        tab=lookups(s,90)
        for a,v in BACKGROUNDS.items():
            table=Merges(s,v,bs,tab)
            tag=name(key,t,a)
            extract(table,tag)
            print(tag,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
            del table
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3:])
