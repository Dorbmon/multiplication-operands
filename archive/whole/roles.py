"""Cross a query's attention weight and its right-operand change across tasks."""
import hashlib
import sys
import time

import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

from run import Model,hooks,archive
from role_plan import (KEYS,OPS,PREFIX,GROUPS,M,P,ROOT,assignments,panel,fact)
from batches import Resume


class Experiment:
    """Use native generation throughout. Modify individual heads only at E."""
    def __init__(self,s,rows):
        self.s=s
        self.n=n=len(rows)
        self.layer=s.layers[34].self_attn
        assert self.layer.head_dim==64 and s.c.num_key_value_heads==8
        self.group=torch.arange(40,device='cuda')//5
        self.r=len(s.encode(PREFIX))+2
        self.e=self.r+1
        data=[]
        keys=[]
        for op in OPS:
            for j in (1,2):
                for row in rows:
                    a,b=row[0],row[j]
                    text,value=fact(op,a,b)
                    ids=s.encode(PREFIX+text)
                    assert len(ids)==self.e+1 and ids[-2:]==s.encode(str(b))+s.encode('=')
                    target=s.encode(str(value))
                    assert len(target)==1 and ids+target+s.nl==s.encode(PREFIX+text+str(value)+'\n')
                    keys.append(target[0])
                    data.append(ids)
        x=torch.tensor(data,device='cuda').view(3,2,n,-1)
        self.labels=torch.tensor(keys,device='cuda').view(3,2,n).transpose(1,2)
        assert torch.equal(x[:,0,:,:self.r],x[:,1,:,:self.r])
        assert torch.equal(x[:,:,:,-2:],x[0:1,:,:,-2:].expand_as(x[:,:,:,-2:]))
        self.cursor=x[:,0,:,-1:].reshape(-1,1)
        self.base=torch.arange(3*n,device='cuda')
        self.cache=s.m.model(x.flatten(0,2)[:,:-1],use_cache=True).cache
        v=self.cache.layers[34].values[:,:,-1].reshape(3,2,n,8,64)
        self.V=v.clone()
        self.orders=self.measure(x)
        # Remove the actual number and equals queries in all ordinary runs.
        # Keep only the prefixes of the original questions.
        self.cache.crop(-2)
        self.cache.batch_select_indices(torch.arange(6*n,device='cuda').view(3,2,n)[:,0].reshape(-1))
        self.delta=self.V[:,1]-self.V[:,0]
        self.worst=0.

    def measure(self,x):
        captured={}
        with hooks() as put:
            def pos(m,a,kw):captured['angles']=kw['position_embeddings']
            def query(m,a,h):captured['q']=h[:,0].view(3,2,self.n,40,64)[:,0]
            def z(m,a):captured['z']=a[0][:,0].view(3,2,self.n,40,64)[:,0]
            put(self.layer,pos,pre=True,kw=True)
            put(self.layer.q_proj,query)
            put(self.layer.o_proj,z,pre=True)
            out=self.s.m(x.flatten(0,2)[:,-1:],cache=self.cache,use_cache=True,logits_to_keep=1)
        self.cache=out.cache
        a=out.logits[:,-1].argmax(-1,keepdim=True)
        q=captured['q']
        c,s=(u[0,0] for u in captured['angles'])
        lo,hi=q.chunk(2,-1)
        q=c*q+s*torch.cat((-hi,lo),-1)
        l=self.cache.layers[34]
        def expanded(t):
            return t.view(3,2,self.n,8,self.e+1,64)[:,0].index_select(2,self.group)
        k=expanded(l.keys)
        v=expanded(l.values)
        attention=((q.unsqueeze(-2)*k).sum(-1)*self.layer.scaling).softmax(-1)
        self.alpha=attention[...,self.r]
        self.z=captured['z']
        self.rebuild=float(((attention.unsqueeze(-1)*v).sum(-2)-self.z).abs().max())
        assert self.rebuild<.001,self.rebuild
        out=self.s.m(a,cache=self.cache,use_cache=True,logits_to_keep=1)
        self.cache=out.cache
        b=out.logits[:,-1].argmax(-1,keepdim=True)
        return torch.cat((a,b),1).reshape(3,2,self.n,2).transpose(1,2)

    def change(self,spec):
        kind,group,a,v=spec
        if kind in ('native','none'):return torch.zeros_like(self.z)
        def source(t,op):
            if op=='own':return t
            return t[OPS.index(op):OPS.index(op)+1].expand_as(t)
        weight=source(self.alpha,a)
        if kind in ('exchange','pair_swap','common','unit'):
            weight=weight.clone()
            if kind in ('exchange','pair_swap'):
                weight[:,:,[12,13]]=self.alpha[:,:,[13,12]]
                if kind=='pair_swap':weight[:,:,[1,20]]=self.alpha[:,:,[20,1]]
            else:
                mx=self.alpha[:,:,[12,13]].amax(-1,keepdim=True)
                weight[:,:,[12,13]]=mx if kind=='common' else 1.
        values=source(self.delta,v)
        if kind in ('literal','same'):
            values=source(self.V[:,int(kind=='literal')],v)-self.V[:,0]
        h=weight.unsqueeze(-1)*values.index_select(2,self.group)
        if kind in ('common','unit'):assert torch.equal(h[:,:,12],h[:,:,13])
        if group=='all':return h
        z=torch.zeros_like(h)
        ix=list(GROUPS[group])
        z[:,:,ix]=h[:,:,ix]
        return z

    def continuation(self,specs):
        q=len(specs)
        n=self.n
        if self.cache.get_seq_length()==self.e+2:self.cache.crop(-2)
        assert self.cache.get_seq_length()==self.e
        self.cache.batch_select_indices(self.base.repeat(q))
        val=self.cache.layers[34].values.view(q,3,n,8,self.e,64)
        direct=[]
        for i,(mode,key,a,v) in enumerate(specs):
            if mode!='native':continue
            val[i,:,:,:,self.r]=self.V[:,int(key!='none')]
            direct.append((i,key))
        edits=torch.stack([self.change(r) for r in specs])
        with hooks() as put:
            def heads(m,t):
                z=t[0].view(q,3,n,40,64)
                result=z+edits
                for j,key in direct:
                    if key in ('M','P'):
                        rest=[h for h in range(40) if h not in GROUPS[key]]
                        result[j,:,:,rest]=self.z[:,:,rest]
                    recon=self.z if key=='none' else self.z+self.change(('read',key,'own','own'))
                    self.worst=max(self.worst,float((result[j]-recon).abs().max()))
                return (result.view_as(t[0]),)
            put(self.layer.o_proj,heads,pre=True)
            out=self.s.m(self.cursor.repeat(q,1),cache=self.cache,use_cache=True,logits_to_keep=1)
        self.cache=out.cache
        first=out.logits[:,-1].view(q,3,n,-1)
        a=first.argmax(-1)
        scores=first.gather(-1,self.labels[None].expand(q,-1,-1,-1))
        # The next query gets the original value. Do not undo the effect
        # on the cached keys and values of the equals query itself.
        self.cache.layers[34].values.view(q,3,n,8,self.e+1,64)[:,:,:,:,self.r]=self.V[:,0]
        out=self.s.m(a.reshape(-1,1),cache=self.cache,use_cache=True,logits_to_keep=1)
        self.cache=out.cache
        b=out.logits[:,-1].argmax(-1).view(q,3,n)
        return torch.stack([a,b],-1),scores[...,1]-scores[...,0]

    def run(self,plan,width):
        specs=list(plan.values())
        parts=[self.continuation(specs[i:i+width]) for i in range(0,len(specs),width)]
        ids,gaps=(torch.cat(z).transpose(0,2) for z in zip(*parts))
        assert ids.shape==(self.n,3,len(plan),2)
        assert torch.isfinite(gaps).all() and self.worst<.001
        norms=self.delta.norm(dim=-1)
        vectors=self.delta.permute(1,2,0,3)
        scaled=torch.nn.functional.normalize(vectors,dim=-1)
        cos=scaled@scaled.transpose(-2,-1)
        return dict(ordinary=self.orders.transpose(0,1).tolist(),labels=self.labels.transpose(0,1).tolist(),
            ids=ids.tolist(),margin=gaps.tolist(),alpha=self.alpha.transpose(0,1).tolist(),
            magnitude=norms.transpose(0,1).tolist(),cos=cos.tolist(),rebuild=self.rebuild,worst=self.worst)


@torch.inference_mode()
def main(key,bs=12,width=10,pilot=False):
    assert key in KEYS
    torch.set_float32_matmul_precision('highest')
    assert not torch.backends.cuda.matmul.allow_tf32
    s=Model(key)
    s.m.float()
    tasks=assignments()
    rows=panel()
    if pilot:rows=rows[:bs]
    meta=dict(s.meta(),dtype='float32',attention='math',tf32=False,prefix=PREFIX)
    meta['verified_bf16_logits']=meta.pop('verified_logits')
    meta['numbers']=[s.encode(str(i)) for i in range(10,1000)]
    assert all(len(x)==1 and s.t.decode(x,skip_special_tokens=False)==str(i)
               for i,x in enumerate(meta['numbers'],10))
    out=dict(key=key,meta=meta,bs=bs,width=width,ops=OPS,plan=tasks,rows=rows)
    digest=hashlib.sha256()
    for f in ('run.py','scheme.py','roles.py','role_plan.py','../generalization/panel_shift.py'):
        digest.update((ROOT/f).read_bytes())
    cache=Resume('granite_roles_'+key,dict(source=digest.hexdigest(),**out),['scoring'])
    out['parts']=[]
    with sdpa_kernel(SDPBackend.MATH):
        for i in range(0,len(rows),bs):
            def forward():return Experiment(s,rows[i:i+bs]).run(tasks,width)
            part=forward() if pilot else cache(i,forward)
            print(key,i,len(rows),time.ctime(),torch.cuda.max_memory_allocated()/2**30,part['rebuild'],part['worst'],flush=True)
            out['parts'].append(part)
    if not pilot:archive(key,'roles',out)


if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
