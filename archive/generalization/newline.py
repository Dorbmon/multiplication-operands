"""Exchange reads on two newline queries and localize the response in Qwen4."""
import gzip
import hashlib
import json
import sys
import time

import torch
from transformers import AutoTokenizer
from transformers.integrations import moe

from newline_plan import (VARIANTS, EXPERT, ANCHORS, CHAT, TEMPLATES, DATA, ROOT, SITES,
                          sample, FOUR, question, items, layout, plan)
from runtime import Model
from interchange import hooks
from consensus import capture_terms
from batches import Resume


def validate(model,pairs,variant,turns):
    key = model.key
    path = model.path if key!="q4" else model.path/"tokenizer-compat"
    digest = hashlib.sha256((path/"chat_template.jinja").read_bytes()).hexdigest()
    assert digest==TEMPLATES[key]
    t = AutoTokenizer.from_pretrained(path,local_files_only=True)
    options = dict(add_generation_prompt=True,enable_thinking=False)
    if key=="q4":
        options["reasoning_effort"] = "off"
    stop = "<turn|>" if key=="g4" else "<|im_end|>"
    for (n,b,d),row in zip(pairs,turns,strict=True):
        for k,answer,x in (("start","base",b),("target","goal",d)):
            seq = [dict(role="user",content=question(n,x,variant))]
            assert row[k]==t.apply_chat_template(seq,tokenize=True,return_dict=False,**options)
            assert row[answer]==t.encode(str(n*x)+stop,add_special_tokens=False)
    return dict(options=options,digest=digest)


class Exchange:
    def __init__(self,s,variant,bs):
        self.s = s
        self.bs = bs
        self.site = SITES[s.key][0]
        self.spec = plan(s.key,variant)
        self.p = self.spec["sites"]
        self.r = self.p["R"]
        self.start = self.p["E"]
        self.names = self.spec["names"]
        self.row = {k:i for i,k in enumerate(self.names)}
        self.ix = {self.site:[self.row[k] for k in self.spec["first"]]}
        self.att = s.layers[self.site].self_attn
        self.mask = None
        self.moe = s.key=="q4"
        if self.moe:
            self.mlp = s.layers[32].mlp
            self.ix[31] = [self.row[k] for k in self.spec["second"]]

    def group(self,x):
        return x.unflatten(0,(len(self.names),self.bs))

    def value(self,h,site):
        x = self.group(h.clone())
        p = self.row
        # Only R differs in the two prompts. No earlier edit can reach it.
        if site==31:
            for k in ANCHORS:
                assert torch.equal(x[p[k],:,self.r],x[p["plain"],:,self.r])
        x[self.ix[site],:,self.r] = x[p["target"],:,self.r].clone()
        return x.flatten(0,1)

    def head(self,args,site):
        h = self.group(args[0].clone())
        ii = self.ix[site]
        original = h[self.row["plain"]]
        if site==31:
            # All queries strictly after R retain their own computation.
            h[ii,:,self.r] = original[:,self.r].clone()
        else:
            d = self.att.head_dim
            heads = h.shape[-1]//d
            if self.mask is None:
                sel = torch.zeros((len(ii),1,h.shape[2],heads,1),device=h.device,dtype=torch.bool)
                for j,(name,where) in enumerate(self.spec["first"].items()):
                    sel[j,0,where] = True
                    if name in self.spec["group"]:
                        assert heads==16
                        sel[j,0,:,[i for i in range(heads) if i not in FOUR]] = False
                self.mask = sel
            shape = (-1,d)
            out = torch.where(self.mask,h[ii].unflatten(-1,shape),original.unflatten(-1,shape))
            h[ii] = out.flatten(-2)
        return (h.flatten(0,1),*args[1:])

    def tail(self,h):
        return h.reshape(len(self.names),self.bs,-1,h.shape[-1])[:,:,self.start:]

    def record(self,m,args,h):
        if m is self.mlp.gate:
            self.router,self.weight = self.tail(h[2]),self.tail(h[1])
        elif m is self.mlp.shared_expert:
            self.shared = self.tail(h)
        else:
            self.scale = self.tail(h)

    def inject(self,m,args,h):
        x,z = self.tail(args[0]),self.tail(h)
        dest = [self.row[k] for k in EXPERT]
        same = [self.row[base] for base,*_ in EXPERT.values()]
        assert torch.equal(x[dest],x[same]) and torch.equal(z[dest],z[same])
        assert torch.equal(self.weight[dest],self.weight[same]) and torch.equal(self.router[dest],self.router[same])
        self.exchanges += 1
        result = h.clone()
        tail = self.tail(result)
        # Re-evaluate one pair of inputs per distinct donor and receiver.
        # Expert weights always come from the receiver.
        work = {}
        for name,(base,source,idx,position) in EXPERT.items():
            work.setdefault((base,source),[]).append((name,idx,position))
        for (base,source),ops in work.items():
            a,b = self.row[base],self.row[source]
            w,route = self.weight[a],self.router[a]
            vals = torch.cat((x[a],x[b])).flatten(0,1)
            ids = route.flatten(0,1).repeat(2,1)
            weights = w.flatten(0,1).repeat(2,1)
            with capture_terms() as terms:
                native = m.experts(vals,ids,weights)
            assert len(terms)==1
            orig,changed = terms[0].chunk(2)
            shared = self.shared[a]*self.scale[a].sigmoid()
            assert torch.equal(native.chunk(2)[0].reshape_as(shared)+shared,z[a])
            for name,idx,position in ops:
                if idx is None:
                    swap = z[b]
                else:
                    use = (route==idx).flatten(0,1)[...,None]
                    responses = torch.where(use,changed,orig)
                    swap = moe._weighted_sum(responses,w.flatten(0,1)).reshape_as(shared)+shared
                    off = ~(route==idx).any(-1)
                    assert torch.equal(swap[off],z[a][off])
                where = torch.arange(self.start,self.start+z.shape[2],device=h.device)
                if position=="all":
                    apply = where>=self.start
                elif position=="rest":
                    apply = where!=self.p["N"]
                else:
                    apply = where==self.p[position]
                    assert apply.any()
                v = torch.where(apply[None,:,None],swap,z[a])
                tail[self.row[name]] = v
                assert torch.equal(self.tail(result)[self.row[name]],v)
        assert torch.equal(tail[self.row["sham"]],z[self.row["two"]])
        select = [self.row[k] for k in ANCHORS]
        self.route_data = dict(indices=self.router[select].tolist(),weights=self.weight[select].float().tolist())
        return result

    def run(self,rows):
        assert len(rows)==self.bs
        self.exchanges,self.route_data = 0,None
        def tok(q,y):
            return torch.tensor([v[q]+v[y][:-1] for v in rows],device="cuda")
        seq = tok("start","goal").repeat(len(self.names),1)
        self.group(seq)[self.row["clean"]] = tok("start","base")
        self.group(seq)[self.row["target"]] = tok("target","goal")
        with hooks() as add:
            for j in self.ix:
                att = self.s.layers[j].self_attn
                add(att.v_norm if hasattr(att,"v_norm") else att.v_proj,lambda m,a,h,j=j:self.value(h,j))
                add(att.o_proj,lambda m,a,j=j:self.head(a,j),pre=True)
            if self.moe:
                for m in [self.mlp.gate,self.mlp.shared_expert,self.mlp.shared_expert_gate]:
                    add(m,self.record)
                add(self.mlp,self.inject)
            h = self.s.m.model(seq,use_cache=False).last_hidden_state[:,self.p["P"]:]
        assert self.exchanges==int(self.moe) and h.shape[1]==4
        # Identical projection layout in every arm.
        saved = self.s.digits+[layout(self.s.key)[4]]
        scores,ids = [],[]
        for a in self.group(h):
            y = self.s.m.lm_head(a.contiguous())
            cap = getattr(self.s.c,"final_logit_softcapping",None)
            if cap is not None:
                y = torch.tanh(y/cap)*cap
            ids.append(y.argmax(-1))
            scores.append(y[:,:,saved].float())
        for x in (ids,scores):
            get = lambda k:x[self.row[k]]
            assert torch.equal(get("plain"),get("empty"))
            assert torch.equal(get("clean")[:,0],get("plain")[:,0])
            if self.moe:
                assert torch.equal(get("sham"),get("two"))
        return dict(ids=torch.stack(ids).tolist(),scores=torch.stack(scores).tolist(),route=self.route_data)


@torch.inference_mode()
def main(key,bs,pilot=False):
    assert key in CHAT
    s = Model(key)
    sig = hashlib.sha256()
    for name in ("newline","newline_plan","chat_plan"):
        sig.update((ROOT/(name+".py")).read_bytes())
    rows = list(map(list,sample("test")))
    if pilot:
        rows = rows[:bs]
    assert len(rows)%bs==0
    for variant in VARIANTS:
        tag = f"newline_{key}_{variant}"
        dst = DATA/(tag+".json.gz")
        if not pilot and dst.exists():
            continue
        turns = items(key,variant,rows)
        study = Exchange(s,variant,bs)
        obj = dict(key=key,variant=variant,meta=s.meta(),spec=study.spec,bs=bs,pairs=rows,turns=turns,
                   site=study.site,template=validate(s,rows,variant,turns))
        cache = Resume(tag+("_pilot" if pilot else ""),dict(obj,code=sig.hexdigest()),[])
        obj["parts"] = []
        for off in range(0,len(rows),bs):
            obj["parts"].append(cache(off,lambda:study.run(turns[off:off+bs])))
            if key in ("q4","g4") or off%(bs*5)==0:
                print(tag,off,len(rows),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        if not pilot:
            tmp = dst.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(json.dumps(obj,separators=(",",":"),allow_nan=False).encode(),mtime=0))
            tmp.replace(dst)


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),"--pilot" in sys.argv)
