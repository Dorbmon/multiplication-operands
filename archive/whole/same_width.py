"""Control decimal widths and send an unchanged contribution to a different output matrix."""
import hashlib
import sys
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel

from same_width_plan import ROOT,KEYS,OPS,PREFIX,plans,samples
from roles import Experiment,Model,archive,Resume


class Transfer(Experiment):
    def change(self,spec):
        kind,pair,src,digit=spec
        if kind not in ('redirect','head','sum'):return super().change(spec)
        origin,dest,partner=(12,13,1) if pair=='M' else (13,12,20)
        change=super().change(('read',pair,src,digit))
        if pair not in self.routes:
            # Each product is the actual contribution of a head to the
            # change before the block's common residual multiplier.
            weight=self.layer.o_proj.weight
            def project(x,h):
                return F.linear(x,weight[:,64*h:64*(h+1)])
            v=change[:,:,origin]
            a,b=project(v,origin),project(v,dest)
            p=project(change[:,:,partner],partner)
            norm=lambda z:z.norm(dim=-1)
            own,other=norm(a),norm(b)
            before,after=norm(a+p),norm(b+p)
            self.routes[pair]=(own/other,before/after)
            r,t=self.routes[pair]
            self.sizes[pair]=torch.stack([own,other,before,after,norm(project(v*r.unsqueeze(-1),dest)),
                     norm(project(v*t.unsqueeze(-1),dest)+project(change[:,:,partner]*t.unsqueeze(-1),partner))],-1)
        delta=torch.zeros_like(change)
        delta[:,:,dest]=change[:,:,origin]
        delta[:,:,partner]=change[:,:,partner]
        r,t=self.routes[pair]
        if kind=='head':delta[:,:,dest]*=r.unsqueeze(-1)
        if kind=='sum':delta*=t[...,None,None]
        return delta

    def run(self,tasks,width):
        self.routes,self.sizes={},{}
        out=super().run(tasks,width)
        shape=torch.stack([self.sizes[k] for k in ('M','P')],2).transpose(0,1)
        assert torch.isfinite(shape).all() and (shape>0).all()
        error=(shape[...,[0,2]]/shape[...,4:]-1).abs().max()
        assert error<.0001
        out.update(size=shape.tolist())
        return out


@torch.inference_mode()
def main(key,bs,width,pilot=False):
    assert key in KEYS
    torch.set_float32_matmul_precision('highest')
    assert not torch.backends.cuda.matmul.allow_tf32
    s=Model(key)
    s.m.float()
    tasks=plans()
    meta=dict(s.meta(),dtype='float32',attention='math',tf32=False,prefix=PREFIX)
    meta['verified_bf16_logits']=meta.pop('verified_logits')
    meta['numbers']=[s.encode(str(i)) for i in range(10,1000)]
    assert all(len(x)==1 and s.t.decode(x,skip_special_tokens=False)==str(i)
               for i,x in enumerate(meta['numbers'],10))
    name='same_width'
    rows=samples()
    out=dict(key=key,meta=meta,bs=bs,width=width,ops=OPS,plan=tasks,rows=rows)
    sig=hashlib.sha256()
    for f in ('same_width.py','same_width_plan.py','run.py','scheme.py','roles.py','role_plan.py',
              '../generalization/panel_shift.py'):
        sig.update((ROOT/f).read_bytes())
    cache=Resume('granite_'+name+'_'+key,dict(source=sig.hexdigest(),**out),['scoring'])
    out['results']={}
    with sdpa_kernel(SDPBackend.MATH):
        for tag,items in rows.items():
            out['results'][tag]=[]
            for j in range(0,len(items),bs):
                def run():return Transfer(s,items[j:j+bs]).run(tasks,width)
                obs=run() if pilot else cache(tag+str(j),run)
                out['results'][tag].append(obs)
                print(tag,key,j,len(items),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
                if pilot:break
    if not pilot:archive(key,name,out)


if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
