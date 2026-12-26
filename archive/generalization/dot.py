"""Remove a query-key interaction at three different points in the attention computation."""
import gzip
import hashlib
import json
import sys
import time

import torch

from dot_plan import (CORNERS, DATA, HEADS, MODES, PANELS, ROOT, SETS, TEAMS, names, rows)
from batches import Resume
sys.path.insert(0,str(ROOT.parent/"circuit"))
from engine import Batch,Model,metadata,rotate_half


def mixed(z):
    return (z[1][1]-z[1][0])-(z[0][1]-z[0][0])


class Crossing:
    def __init__(self,s,bs):
        self.s,self.bs = s,bs
        self.names = names()
        self.pos = {k:i for i,k in enumerate(self.names)}
        self.n = len(self.names)
        self.a = self.n-3
        self.m = self.n+2*self.a
        self.edits = slice(3,self.n)
        self.left = slice(self.n,self.n+self.a)
        self.right = slice(self.n+self.a,None)
        self.repeats = slice(self.n,None)
        background,queries,keys,modes = [],[],[],[]
        for name in self.names[3:]:
            back,corner,*op = name.split("_")
            background.append(int(back=="h"))
            queries.append(int(corner[0]))
            keys.append(int(corner[1]))
            if len(op)!=2:
                modes.append([""]*HEADS)
                continue
            mode,team = op
            if team in ("first","later"):
                mode += "_"+team
                team = "all"
            modes.append([mode if i in SETS[team] else "" for i in range(HEADS)])
        tensor = lambda x:torch.tensor(x,device="cuda")
        self.origin = tensor(background)
        self.query = tensor(queries)
        self.key = tensor(keys)
        self.qidx = torch.arange(self.a,device="cuda")+self.n+self.query*self.a
        self.sham = tensor([i for i,k in enumerate(self.names) if k.endswith("_sham")])
        self.controls = tensor([self.pos[k[:-5]] for k in self.names if k.endswith("_sham")])
        self.anchor = tensor([[self.pos[b+"_"+c]-3 for c in CORNERS] for b in "ah"])
        self.weights = {}
        for first,which in [(True,"first"),(False,"later")]:
            self.weights[first] = {}
            for t in MODES:
                self.weights[first][t] = tensor([[k in (t,t+"_"+which) for k in group] for group in modes])
        self.qa = tensor(queries).bool()[:,None,None]
        self.ka = tensor(keys).bool()[:,None,None]

    def group(self,t):
        return t.unflatten(0,(self.m,self.bs))

    def project(self,z,term,b):
        x = self.group(z.clone())
        if term=="Q":
            x[self.edits,:,-1] = x[self.qidx,:,-1]
            co,si = self.rope
            q = x.flatten(0,1).view(b.n,-1,HEADS,64).transpose(1,2)
            self.q = self.group((q*co[:,None]+rotate_half(q)*si[:,None])[:,:,-1].float())
        elif b.i==0:
            assert x.shape[2]==2
            if term=="K":
                x[self.edits,:,0] = x[self.key,:,0]
            else:
                x[self.edits,:,0] = x[2,:,0].clone()
        return x.flatten(0,1)

    def update(self,b,a,inputs):
        x = inputs[0].clone()
        head = self.group(x.view(b.n,-1,HEADS,64))
        if not b.i:
            head[self.edits,:,0] = head[self.origin,:,0]
        actual = head[self.edits,:,-1]
        raw = actual.float()
        trail = b.past.layers[16]
        k = self.group(trail.keys)[self.edits].index_select(2,b.group).float()
        v = self.group(trail.values)[self.edits].index_select(2,b.group).float()
        # The ordinary reference rows at 0 and 1 provide the two rotary keys at R.
        key = self.group(trail.keys)[:2,:,:,b.r].index_select(2,b.group).float()
        assert torch.equal(k[:,:,:,b.r],key[self.key])
        q = [self.q[self.left],self.q[self.right]]
        assert torch.equal(self.q[self.edits],self.q[self.qidx])
        zR = v[:,:,:,b.r]
        u,p,z,B = [],[],[],[]
        for t in q:
            score = (t.unsqueeze(-2)@k.transpose(-2,-1)).squeeze(-2)*a.scaling
            score[:,:,:,b.r] = -torch.inf
            base = torch.logsumexp(score,-1)
            outside = (score.softmax(-1).unsqueeze(-2)@v).squeeze(-2)
            ui = [(t*w).sum(-1)*a.scaling-base for w in key]
            pi = [torch.sigmoid(w) for w in ui]
            zi = [outside+w[...,None]*(zR-outside) for w in pi]
            u.append(ui)
            p.append(pi)
            z.append(zi)
            B.append(outside)
        dot = ((q[1]-q[0])*(key[1]-key[0])).sum(-1)*a.scaling
        residual = (dot-mixed(u)).abs()
        assert torch.isfinite(dot).all() and residual.max()<1.e-4
        idx = lambda values:torch.where(self.qa,torch.where(self.ka,values[1][1],values[1][0]),
                                        torch.where(self.ka,values[0][1],values[0][0]))
        curr = idx(p)
        other = torch.where(self.qa[...,None],B[1],B[0])
        prob = mixed(p)
        write = mixed(z)
        shift = {
            "odds":(torch.sigmoid(idx(u)-dot)-curr)[...,None]*(zR-other),
            "prob":-prob[...,None]*(zR-other),
            "write":-write,
        }
        manual = torch.where(self.qa[...,None],torch.where(self.ka[...,None],z[1][1],z[1][0]),
                             torch.where(self.ka[...,None],z[0][1],z[0][0]))
        mask = self.weights[b.i==0]
        changed = raw+sum(shift[t]*w[:,None,:,None] for t,w in mask.items())
        invalid = ((curr-prob<0)|(curr-prob>1))&mask["prob"][:,None,:]
        self.failed.append(invalid[:,:self.keep].sum(2))
        assert torch.equal(head[self.sham,:,-1],head[self.controls,:,-1])
        if b.i==0:
            # At E there is no generated history. The corner reconstructions
            # must agree at fixed background even in different replay rows.
            fields = dict(dot=dot,du=mixed(u),dp=prob,dz=write.norm(dim=-1),
                          p=curr,err=(manual-raw).norm(dim=-1),length=manual.norm(dim=-1))
            for t in ("dot","du","dp","dz"):
                tmp = fields[t][self.anchor]
                assert torch.allclose(tmp,tmp[:,:1].expand_as(tmp),atol=1.e-5,rtol=1.e-5)
            self.geometry = {k:t[self.anchor][:,:,:self.keep].clone() for k,t in fields.items()}
        actual.copy_(changed.to(actual.dtype))
        return (x,*inputs[1:])

    def hooks(self,b,add):
        att = b.layers[16].self_attn

        def capture(m,args,kw):
            self.rope = kw["position_embeddings"]
        add(att,capture,pre=True,with_kwargs=True)
        for term,proj in zip("QKV",(att.q_proj,att.k_proj,att.v_proj)):
            add(proj,lambda m,args,out,t=term:self.project(out,t,b))
        add(att.o_proj,lambda m,inputs:self.update(b,att,inputs),pre=True)

    def batch(self,part):
        self.keep = len(part)
        items = part+[part[-1]]*(self.bs-self.keep)
        sources = [0,1,2]+self.origin.tolist()+[0]*self.a+[1]*self.a
        b = Batch(self.s,[(v[0],v[t+1]) for t in sources for v in items])
        x = b.suffix
        tokens,scores,self.failed = [],[],[]
        for i in range(5):
            b.i = i
            logits = b.step(x,self.hooks)
            ids = self.group(logits.argmax(-1))
            digits = self.group(logits[:,self.s.digits+[198]].float())
            for arr in (ids,digits):
                assert torch.equal(arr[self.sham],arr[self.controls])
            tokens.append(ids[:self.n,:self.keep].clone())
            scores.append(digits[:self.n,:self.keep].clone())
            ids[self.repeats] = ids[self.edits].repeat(2,1)
            x = ids.reshape(-1,1)
        return dict(ids=torch.stack(tokens,2).tolist(),scores=torch.stack(scores,2).tolist(),
                    invalid=torch.stack(self.failed,2).tolist(),geometry={k:t.tolist() for k,t in self.geometry.items()})


@torch.inference_mode()
def main(panel,bs,pilot=False):
    assert panel in PANELS
    s = Model()
    torch.set_float32_matmul_precision("highest")
    exp = Crossing(s,bs)
    values = rows(panel)
    if pilot:
        values = values[:bs]+values[-max(1,bs-1):]
    meta = dict(meta=metadata(),prefix=s.prefix,panel=panel,names=names(),bs=bs,items=values)
    tag = "dot_"+panel
    sha = hashlib.sha256()
    for name in ("dot","dot_plan","key_plan","identity_plan","across_plan"):
        sha.update((ROOT/(name+".py")).read_bytes())
    sha.update((ROOT.parent/"circuit"/"engine.py").read_bytes())
    resume = Resume(tag+("_pilot" if pilot else ""),dict(meta,sha=sha.hexdigest()),[])
    data = []
    for off in range(0,len(values),bs):
        data.append(resume(off,lambda:exp.batch(values[off:off+bs])))
        if off%(10*bs)==0:
            print(tag,off,len(values),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    if pilot:
        print("controls passed",flush=True)
        return
    name = DATA/(tag+".json.gz")
    t = name.with_suffix(".part")
    t.write_bytes(gzip.compress(json.dumps(dict(meta,batches=data),allow_nan=False,separators=(",",":")).encode(),
                                mtime=0,compresslevel=5))
    t.replace(name)


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),"pilot" in sys.argv)
