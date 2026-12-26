"""Free four-answer test. Only E comes from a donor. H generates the tens."""
import gzip
import hashlib
import json
import sys
import time
from functools import partial

import torch
from transformers.integrations import moe

from columns_plan import (AT, CORE, DATA, KEYS, ONE, ORDER, PROMPTS, ROOT, SITES,
                          label, modes, names, rows)
from batches import Resume
from consensus import capture_terms
from interchange import hooks
from repeat import set_prefix
from runtime import Model


class Columns:
    def __init__(self, model, batch):
        self.s = s = model
        key = self.key = s.key
        self.bs = batch
        self.at = AT[key]
        self.mlp = s.layers[self.at].mlp
        self.names = names(key)
        self.num = len(self.names)
        ix = self.names.index
        pos = lambda mode,u,v: ix(label(mode,u,v))
        self.read = [ix("edited"),ix("sham_d")]+[pos(t,u,"d") for t in modes(key) for u in ("m","r")]
        self.dst = [pos("full",u,v) for u,v in ORDER]
        self.donor = [ix(u) for u,v in ORDER]
        self.whole = [pos("whole",u,v) for u,v in ORDER] if key=="q4" else []
        self.sham = [ix("sham_b"),ix("sham_d")]
        self.anchor = [ix("n"),ix("edited")]
        self.base = {k:ix("edited" if k.endswith("d") else "n") for k in self.names[5:]}
        self.trace = {k:pos("full",u,v) for t in ("all","core","other","one")
                      for u,v in ORDER for k in [pos(t,u,v)]}
        self.trace.update(dict(zip(self.sham,self.anchor)))
        self.matched = sorted(set(self.read+list(self.trace)))
        self.copy = {k:self.num+j for j,k in enumerate(self.matched)}
        self.count = self.num+len(self.matched)
        self.width = s.e+4
        self.h = s.e+1
        self.cross = {}
        for layer in range(self.at+1,len(s.layers)):
            kinds = {i:"all" for i in self.sham}
            for u,v in ORDER:
                kinds[pos("all",u,v)] = "all"
                if layer==ONE[key]:
                    kinds[pos("one",u,v)] = "all"
                core = CORE[key].get(layer)
                if core is None:
                    kinds[pos("other",u,v)] = "all"
                else:
                    kinds[pos("core",u,v)] = core
                    if core!="all":
                        kinds[pos("other",u,v)] = [i for i in range(s.c.num_attention_heads) if i not in core]
            self.cross[layer] = kinds

    def group(self,t):
        return t.unflatten(0,(self.count,self.bs))

    def pre(self,i,m,a):
        # The auxiliary rows were given the very same tokens as their
        # measured counterparts, including all tokens generated so far.
        z = self.group(a[0].clone())
        sel = self.read if i in SITES[self.key] else list(self.cross[i])
        twin = [self.copy[j] for j in sel]
        z[twin] = z[sel]
        if i in self.cross:
            src = [self.trace[j] for j in sel]
            z[twin,:,self.s.e] = z[src,:,self.s.e]
            assert torch.equal(z[sel,:,self.h],z[twin,:,self.h])
        return (z.flatten(0,1),*a[1:])

    def value(self,m,a,out):
        x = self.group(out.clone())
        x[[self.copy[k] for k in self.read],:,self.s.r] = x[1,:,self.s.r].clone()
        self.nv += 1
        return x.flatten(0,1)

    def heads(self,i,dim,m,a):
        h = self.group(a[0].clone()).unflatten(-1,(-1,dim))
        if i in SITES[self.key]:
            # Only the auxiliary rows have a different value at R. The
            # actual run gets selected head responses, from E onwards.
            layers = SITES[self.key][i]
            to = h[self.read]
            alt = h[[self.copy[k] for k in self.read]]
            to[:,:,self.s.e:,layers] = alt[:,:,self.s.e:,layers]
            h[self.read] = to
            self.no += 1
        else:
            assert i==22 and self.key=="q25"
            for j,keep in self.cross[i].items():
                if keep=="all":
                    continue
                # At H the only difference in the inputs is E. Transfer
                # the designated attention responses before projection.
                h[j,:,self.h,keep] = h[self.copy[j],:,self.h,keep]
            self.na += 1
        return (h.flatten(-2).flatten(0,1),*a[1:])

    def post(self,i,m,a,out):
        # All other positions keep the output of the unmodified block.
        # The incoming H change still contributes normally in later blocks.
        z = self.group(out.clone())
        ii = [j for j,v in self.cross[i].items() if v=="all"]
        copies = [self.copy[j] for j in ii]
        z[ii,:,self.h] = z[copies,:,self.h]
        assert torch.equal(z[self.sham],z[self.anchor])
        self.nh += 1
        return z.flatten(0,1)

    def at_e(self,v):
        return v.reshape(self.count,self.bs,self.width,-1)[:,:,self.s.e]

    def router(self,m,a,z):
        self.ids = self.at_e(z[2])[self.dst]
        self.weights = self.at_e(z[1])[self.dst]

    def shared(self,m,a,z):
        if m is self.mlp.shared_expert:
            self.shared_write = self.at_e(z)[self.dst]
        else:
            self.shared_gate = self.at_e(z)[self.dst]

    def expert(self,m,x,z):
        ids = self.ids.flatten(0,1)
        weight = self.weights.flatten(0,1)
        shared = self.shared_write*torch.sigmoid(self.shared_gate)
        both = x[self.dst+self.donor].flatten(0,1)
        with capture_terms() as records:
            native = m.experts(both,ids.repeat(2,1),weight.repeat(2,1))
        assert len(records)==1
        assert torch.equal(native.chunk(2)[0].reshape_as(shared)+shared,z[self.dst])
        old,new = records[0].chunk(2)
        on = ids==135
        y = moe._weighted_sum(torch.where(on[...,None],new,old),weight).reshape_as(shared)+shared
        self.used = on.any(-1).view(len(self.dst),self.bs)
        assert torch.equal(y[~self.used],z[self.dst][~self.used])
        return y

    def exchange(self,m,a,out):
        x = self.at_e(a[0])
        z = self.at_e(out)
        dest = list(range(5,self.num))
        orig = [self.base[t] for t in self.names[5:]]
        assert torch.equal(x[dest],x[orig]) and torch.equal(z[dest],z[orig])
        result = out.clone()
        write = self.at_e(result)
        if self.key=="q25":
            write[self.dst] = z[self.donor]
            self.used = torch.ones(len(self.dst),self.bs,dtype=torch.bool,device=z.device)
        else:
            write[self.dst] = self.expert(m,x,z)
            write[self.whole] = z[self.donor]
        if self.source is None:
            self.source = write[:self.num].clone()
        assert torch.equal(write[:self.num],self.source)
        self.ne += 1
        return result

    def install(self,add):
        s = self.s
        for i in SITES[self.key]:
            add(s.layers[i],partial(self.pre,i),pre=True)
            att = s.layers[i].self_attn
            add(att.v_norm if hasattr(att,"v_norm") else att.v_proj,self.value)
            add(att.o_proj,partial(self.heads,i,att.head_dim),pre=True)
        if self.key=="q4":
            add(self.mlp.gate,self.router)
            for part in (self.mlp.shared_expert,self.mlp.shared_expert_gate):
                add(part,self.shared)
        add(self.mlp,self.exchange)
        for i in self.cross:
            add(s.layers[i],partial(self.pre,i),pre=True)
            if self.key=="q25" and i==22:
                att = s.layers[i].self_attn
                add(att.o_proj,partial(self.heads,i,att.head_dim),pre=True)
            add(s.layers[i],partial(self.post,i))

    def run(self,part):
        s = self.s
        n = len(part)
        a = part+part[-1:]*(self.bs-n)
        facts = [[(r[j],r[k]) for r in a] for j,k in ((0,1),(0,2),(3,5),(4,5))]
        # Constant tensor dimensions make the equality checks insensitive
        # to kernel selection. No future answer tokens are provided.
        x = torch.stack([s.batch(f) for f in facts+[facts[0]]*(self.num-4)])
        x = torch.nn.functional.pad(x,(0,3),value=s.nl[0])
        predictions, scores = [], []
        self.source = None
        self.ne = self.nv = self.no = self.na = self.nh = 0
        with hooks() as add:
            self.install(add)
            for step in range(4):
                y = torch.cat([x,x[self.matched]]).flatten(0,1)
                h = s.m.model(y,use_cache=False).last_hidden_state
                state = self.group(h)[:self.num,:,s.e:]
                if step:
                    assert torch.equal(state[:,:,:step],previous)
                previous = state[:,:,:step+1].clone()
                logits = s.m.lm_head(state[:,:,step].contiguous())
                assert not getattr(s.c,"final_logit_softcapping",None)
                assert torch.equal(logits[self.sham],logits[self.anchor])
                if not step:
                    j = list(self.trace)
                    k = [self.base[self.names[q]] for q in j]
                    assert torch.equal(logits[j],logits[k])
                pred = logits.argmax(-1)
                predictions.append(pred[:,:n])
                scores.append(logits[:,:n,s.digits+s.nl].float())
                if step<3:
                    x[:,:,s.e+step+1] = pred
                del logits
        assert self.ne==4 and self.nv==self.no==4*len(SITES[self.key])
        assert self.nh==4*len(self.cross) and self.na==4*(self.key=="q25")
        return dict(ids=torch.stack(predictions,2).tolist(),scores=torch.stack(scores,2).tolist(),
                    used=self.used[:,:n].tolist())


@torch.inference_mode()
def main(key,bs,pilot=False):
    assert key in KEYS
    torch.set_float32_matmul_precision("highest")
    s = Model(key)
    source = hashlib.sha256()
    for name in ("columns","columns_plan","plan"):
        source.update((ROOT/(name+".py")).read_bytes())
    for tag,prefix in PROMPTS.items():
        set_prefix(s,prefix)
        trial = Columns(s,bs)
        items = rows()
        header = dict(key=key,tag=tag,bs=bs,meta=s.meta(),rows=items,names=trial.names,
                      helpers=trial.matched,sites=SITES[key],source=AT[key],core=CORE[key],one=ONE[key])
        name = "columns_"+key+"_"+tag
        file = DATA/(name+".json.gz")
        if not pilot and file.exists():
            continue
        stage = Resume(name,dict(header,signature=source.hexdigest()),["repeat","consensus"])
        parts = []
        for j in range(0,len(items),bs):
            run = lambda:trial.run(items[j:j+bs])
            parts.append(run() if pilot else stage(j,run))
            print(name,j,len(items),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
            if pilot:
                break
        if not pilot:
            tmp = file.with_suffix(".part")
            tmp.write_bytes(gzip.compress(json.dumps(dict(header,parts=parts),
                           separators=(",",":"),allow_nan=False).encode(),mtime=0))
            tmp.replace(file)


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),"--pilot" in sys.argv)
