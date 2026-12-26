"""Is one expert's input at E necessary when a multiplier change keeps the first digit?"""
import gzip
import hashlib
import json
import sys
import time

import torch
from transformers.integrations import moe

from overlap_plan import DATA, ROOT, SITE, SITES, STUDIES, cases, names, variants
from batches import Resume
from interchange import hooks
from consensus import capture_terms
from runtime import Model
from individual_plan import setups


class Continuation:
    def __init__(self,s,study):
        self.s = s
        self.mlp = s.layers[SITE].mlp
        self.study = study
        assert setups()["both"]==SITES
        self.spec = variants(study)
        self.names = names(study)
        self.pos = {k:i for i,k in enumerate(self.names)}
        self.count = len(self.names)
        self.change = [self.pos["edited"]]+[self.pos[k] for k,(skip,*_) in self.spec.items() if skip==1]
        self.dst = [self.pos[k] for k in self.spec]
        ref = lambda t:self.pos[t] if isinstance(t,str) else self.pos["edited" if t else "plain"]
        self.original = [ref(skip) for skip,route,other,k,win in self.spec.values()]
        self.own = [ref(route) for skip,route,other,k,win in self.spec.values()]
        self.source = [ref(other) for skip,route,other,k,win in self.spec.values()]
        self.expert = torch.tensor([k if k is not None else -2 for _,_,_,k,_ in self.spec.values()],device="cuda")
        self.when = torch.tensor([[t in ("all","E" if j==0 else "later") for j in range(4)]
                                   for _,_,_,_,t in self.spec.values()],device="cuda")
        assert set(k[-1] for k in self.spec.values())<=set(["all","E","later"])

    def group(self,x):
        return x.unflatten(0,(self.count,self.bs))

    def tail(self,x):
        return x.reshape(self.count,self.bs,-1,x.shape[-1])[:,:,self.s.e:]

    def value(self,m,a,out):
        x = self.group(out.clone())
        x[self.change,:,self.s.r] = x[self.pos["target"],:,self.s.r].clone()
        return x.flatten(0,1)

    def head(self,m,args,layer,att):
        x = self.group(args[0].clone()).unflatten(-1,(-1,att.head_dim))
        assert x.shape[-2]==16
        ref = x[self.pos["plain"]]
        x[self.change,:,self.s.r] = ref[:,self.s.r].clone()
        if layer==27:
            keep = [k for k in range(16) if k not in SITES[27]]
            z = x[self.change]
            z[:,:,self.s.e:,keep] = ref[:,self.s.e:,keep]
            x[self.change] = z
        return (x.flatten(-2).flatten(0,1),*args[1:])

    def gate(self,m,args,out):
        self.router = self.tail(out[2])
        self.weight = self.tail(out[1])

    def shared(self,m,args,out):
        if m is self.mlp.shared_expert_gate:
            self.scale = self.tail(out)
        else:
            self.path = self.tail(out)

    def exchange(self,m,args,out):
        x = self.tail(args[0])
        assert x.shape[2]==4 and torch.equal(x[self.dst],x[self.original])
        z = self.tail(out)
        assert torch.equal(z[self.dst],z[self.original])
        route = self.router[self.own]
        w = self.weight[self.own]
        ix = route==self.expert[:,None,None,None]
        use = ix&self.when[:,None,:,None]
        replace = (self.expert==-1)[:,None,None]&self.when[:,None,:]
        shared = self.path[self.own]*torch.sigmoid(self.scale[self.own])
        vals = torch.cat([x[self.own],x[self.source]]).flatten(0,2)
        ids = route.flatten(0,2).repeat(2,1)
        weights = w.flatten(0,2).repeat(2,1)
        with capture_terms() as outparts:
            native = m.experts(vals,ids,weights)
        assert len(outparts)==1
        baseline = native.chunk(2)[0].reshape_as(shared)+shared
        assert torch.equal(baseline,z[self.own])
        old,new = outparts[0].chunk(2)
        response = torch.where(use.flatten(0,2)[...,None],new,old)
        update = moe._weighted_sum(response,weights.chunk(2)[0]).reshape_as(shared)+shared
        same = ~use.any(-1)
        assert torch.equal(update[same],baseline[same])
        y = out.clone()
        changed = torch.where(replace[...,None],z[self.source],update)
        self.tail(y)[self.dst] = changed
        assert torch.equal(self.tail(y)[self.dst],changed)
        self.record = ((self.router==135)*self.weight).sum(-1).float()
        self.calls += 1
        return y

    def run(self,rows):
        s = self.s
        self.bs = len(rows)
        orig = [(v["row"][0],v["row"][1]) for v in rows]
        goal = [(v["row"][0],v["row"][2]) for v in rows]
        old = s.batch(orig,[n*b for n,b in orig])
        new = s.batch(goal,[n*d for n,d in goal])
        x = s.batch(orig,[n*d for n,d in goal]).repeat(self.count,1)
        self.group(x)[self.pos["native"]] = old
        self.group(x)[self.pos["target"]] = new
        for k in rows[0]["donors"]:
            facts = [v["donors"][k] for v in rows]
            self.group(x)[self.pos[k]] = s.batch(facts,[n*b for n,b in facts])
        self.calls = 0
        with hooks() as add:
            for layer in SITES:
                a = s.layers[layer].self_attn
                add(a.v_norm if hasattr(a,"v_norm") else a.v_proj,self.value)
                add(a.o_proj,lambda m,args,layer=layer,a=a:self.head(m,args,layer,a),pre=True)
            add(self.mlp.gate,self.gate)
            for unit in [self.mlp.shared_expert,self.mlp.shared_expert_gate]:
                add(unit,self.shared)
            add(self.mlp,self.exchange)
            y = s.m.model(x,use_cache=False).last_hidden_state[:,s.e:]
        assert self.calls==1 and y.shape[1]==4
        tokens,scores = [],[]
        for piece in y.split(64):
            logits = s.m.lm_head(piece.contiguous())
            assert not getattr(s.c,"final_logit_softcapping",None)
            tokens.append(logits.argmax(-1))
            scores.append(logits[:,:,s.digits+s.nl].float())
            del logits
        good = 2 if self.study!="different" else 1
        ret = dict(ids=self.group(torch.cat(tokens)),scores=self.group(torch.cat(scores)))
        for name,vals in ret.items():
            by_name = dict(zip(self.names,vals))
            assert torch.equal(by_name["plain"][:,:good],by_name["native"][:,:good])
            if self.study!="donors":
                assert torch.equal(by_name["read"],by_name["edited"])
                assert torch.equal(by_name["sham"],by_name["plain"])
                for i,j in [("hold_e","hold_135"),("hold_later","read"),
                            ("only_e","only_135"),("only_later","hold_all")]:
                    assert torch.equal(by_name[i][:,0],by_name[j][:,0])
        ret["weight"] = self.record
        return {k:v.tolist() for k,v in ret.items()}


@torch.inference_mode()
def main(bs,studies,trial=False):
    s = Model("q4")
    for study in studies:
        assert study in STUDIES
        tag = "overlap_"+study
        path = DATA/(tag+".json.gz")
        if path.exists() and not trial:
            continue
        items = cases(study)
        job = Continuation(s,study)
        meta = dict(meta=s.meta(),bs=bs,study=study,cases=items,spec=variants(study),names=names(study))
        sha = hashlib.sha256()
        for name in ("overlap","overlap_plan","plan"):
            sha.update((ROOT/(name+".py")).read_bytes())
        cache = Resume(tag,dict(meta,source=sha.hexdigest()),["individual_plan","groups_plan","consensus","scoring"])
        parts = []
        for off in range(0,len(items),bs):
            run = lambda:job.run(items[off:off+bs])
            parts.append(run() if trial else cache(off,run))
            print(tag,off,len(items),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
            if trial:
                break
        if trial:
            continue
        tmp = path.with_suffix(".part")
        tmp.write_bytes(gzip.compress(json.dumps(dict(meta,parts=parts),separators=(",",":"),
                                                 allow_nan=False).encode(),mtime=0))
        tmp.replace(path)


if __name__=="__main__":
    main(int(sys.argv[1]),[k for k in sys.argv[2:] if k!="pilot"],"pilot" in sys.argv)
