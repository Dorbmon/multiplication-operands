"""Full softmax swaps and the exact normalization interaction in H8."""
import sys
import time

import torch

from engine import Batch, Model, ROOT, archive, metadata, rotate_half
from competition_plan import LAYOUTS, MODES, REFERENCES, NAMES, PAIRS, METRICS, change


def score(q,k):
    return (q.unsqueeze(-2)@k.transpose(-1,-2)).squeeze(-2)*(1/8)


def lookup(q,k,v):
    p=score(q,k).softmax(-1)
    return (p.unsqueeze(-2)@v).squeeze(-2)


class Compete:
    def __init__(self,s,rows):
        n=len(rows)
        layout=list(MODES.values())+list(REFERENCES.values())
        self.streams=len(layout)
        self.n=n
        self.dst=[NAMES.index(k) for k in REFERENCES]
        self.ref=list(range(len(NAMES),len(layout)))
        self.check=[NAMES.index(scope+"_TUR") for scope in ("four","all")]
        self.add=[j for j,(u,t) in enumerate(layout) if t=="add"]
        self.double=[j for j,(u,t) in enumerate(layout) if t=="double"]
        self.pick=torch.tensor([[[[p in hs for p in "TUR"] for hs in r]
                                 for r in change(*pair)] for pair in layout],device="cuda",dtype=torch.bool)
        original=[(x,b) for x,b,y,d in rows]
        left=[(y,b) for x,b,y,d in rows]
        right=[(x,d) for x,b,y,d in rows]
        target=[(y,d) for x,b,y,d in rows]
        self.b=Batch(s,original+left+right+target+original*(len(layout)-4))
        self.aux=[]
        self.obj=s.layers[16].self_attn
        self.proj=self.obj.o_proj.weight[:,8*64:9*64].float().T
        self.r=self.b.r
        self.positions=[self.r-3,self.r-2,self.r]
        self.vocab=s.digits+[198]
        assert self.obj.head_dim==64
        assert self.obj.scaling==1/8

    def group(self,x):
        return x.unflatten(0,(self.streams,self.n))

    def enter(self,m,a,kw):
        self.cs=kw["position_embeddings"]

    def query(self,m,a,x):
        c,s=self.cs
        z=x.view(self.b.n,-1,14,64).transpose(1,2)
        self.q=(z*c[:,None]+rotate_half(z)*s[:,None])[:,:,-1].float()

    def control(self,t):
        x=t.clone()
        y=self.group(x)
        y[self.dst,:,-1]=y[self.ref,:,-1]
        return (x,)

    def reads(self,m,a):
        h=a[0]
        native=h[:,-1].reshape(-1,14,64)
        bank=self.b.past.layers[16]
        k,v=[x.index_select(1,self.b.group).float() for x in (bank.keys,bank.values)]
        # Only the entries of ordinary left and right source prompts are visible.
        # Their queries, answers and subsequent positions never supply inputs.
        def sources(x):
            y=self.group(x)
            return torch.stack([y[b,:,:,p] for b,p in zip([1,1,2],self.positions)],dim=2)
        q=self.q
        base=lookup(q,k,v)
        old_k,old_v=k[:,:,self.positions],v[:,:,self.positions]
        dk,dv=sources(k),sources(v)
        k1,v1=k.clone(),v.clone()
        for p,(old,new,source) in enumerate(((old_k,k1,dk),(old_v,v1,dv))):
            selected=torch.where(self.pick[:,None,p,:,:,None],source[None],self.group(old))
            new[:,:,self.positions]=selected.flatten(0,1)
        altered=lookup(q,k1,v1)
        origin=base[:,8]
        # For each branch compute the four normalizations on the same history.
        query=q[:,8]
        def read8(sites):
            keys,values=k[:,8].clone(),v[:,8].clone()
            for j in sites:
                keys[:,self.positions[j]]=dk[:,8,j].repeat(self.streams,1)
                values[:,self.positions[j]]=dv[:,8,j].repeat(self.streams,1)
            return lookup(query,keys,values),keys,values
        left,kl,vl=read8((0,1))
        right,kr,vr=read8((2,))
        joint,kj,vj=read8((0,1,2))
        additive=left+right-origin
        mixed=joint-additive
        def at(x):
            return self.group(x)[self.check]
        torch.testing.assert_close(at(altered[:,8]),at(joint),rtol=1e-4,atol=2e-5)
        dst=self.group(altered)
        dst[self.add,:,8]=self.group(additive)[self.add]
        dst[self.double,:,8]=self.group(joint+mixed)[self.double]
        # Check the exact identity using float64 masses from the same rounded keys.
        # The actual changes above use float32 and are rounded once before W_O.
        def mass(keys):
            return score(at(query).double(),at(keys).double()).logsumexp(-1)
        old=mass(k[:,8])
        dl,dr,dj=[(mass(x)-old).exp() for x in (kl,kr,kj)]
        assert torch.allclose(dj,dl+dr-1,rtol=1e-9,atol=1e-10)
        lhs=at(mixed).double()
        x,y,z=[at(t-origin) for t in (left,right,joint)]
        rhs=-((dr-1)[...,None]*x+(dl-1)[...,None]*y)/dj[...,None]
        err=(lhs-rhs).norm(dim=-1)
        def only_v(t):
            return lookup(at(query),at(k[:,8]),at(t))
        verr=(only_v(vj)-only_v(vl)-only_v(vr)+only_v(v[:,8])).norm(dim=-1)
        kernel=at(native[:,8].float())
        size=lambda a:a.square().sum(-1)
        diffs=[x,y,z,at(mixed)]
        measures=[dl-1,dr-1,dj,err,verr,size(kernel-at(origin)),size(kernel)]
        measures.extend(size(t) for t in diffs)
        measures.extend(size(t@self.proj) for t in diffs)
        self.aux.append(torch.stack(measures,-1).transpose(0,1))
        out=h.clone()
        out[:,-1]=(native.float()+(altered-base)).to(native.dtype).reshape(self.b.n,-1)
        assert torch.equal(self.group(out)[4],self.group(h)[4])
        return (out,)

    def run(self):
        b=self.b
        b.past.crop(self.r)
        x=b.suffix
        answer=[]
        def configure(batch,add):
            add(self.obj,self.enter,pre=True,with_kwargs=True)
            add(self.obj.q_proj,self.query)
            add(self.obj.o_proj,self.reads,pre=True)
            add(b.layers[20].post_attention_layernorm,lambda m,a:self.control(a[0]),pre=True)
        for i in range(4):
            b.i=i
            z=b.step(x,configure)
            y=self.group(z.argmax(-1))
            y[self.ref]=y[self.dst]
            answer.append(y[:len(NAMES)])
            x=y.flatten()[:,None]
        ids=torch.stack(answer,-1)
        aux=torch.stack(self.aux,2)
        assert ids.shape==(len(NAMES),self.n,4)
        assert aux.shape==(self.n,2,4,len(METRICS)) and torch.isfinite(aux).all()
        assert torch.equal(ids[0],ids[NAMES.index("sham")])
        return dict(ids=ids.transpose(0,1).tolist(),aux=aux.tolist())


@torch.inference_mode()
def main(bs=8,pilot=False):
    s=Model()
    for name,prefix in LAYOUTS.items():
        s.prefix=prefix
        s.template=s.t.encode(prefix,add_special_tokens=False)
        s.validated.clear()
        rows=PAIRS[name]()
        if pilot:rows=rows[:bs]
        out=dict(meta=metadata(),layout=name,prefix=prefix,rows=rows,bs=bs,names=NAMES,
                 metrics=METRICS,modes=MODES,references=REFERENCES,parts=[])
        for off in range(0,len(rows),bs):
            out["parts"].append(Compete(s,rows[off:off+bs]).run())
            if off%(bs*4)==0:
                print(name,off,len(rows),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        if not pilot:archive(ROOT/"data"/("competition_"+name+".json.gz"),out)


if __name__=="__main__":main(int(sys.argv[1]))
