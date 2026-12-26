"""Test whether the stored consequences of a helpful tens edit interfere at the units."""
import gzip
import hashlib
import json
import sys
import time

import torch

from reset_plan import NAMES, READS, SOURCES, EXTRA, AT, SITES, ROOT, DATA, ORDER, PROMPTS, label, rows
from columns import Columns, Model, Resume, set_prefix, hooks


class Reset(Columns):
    def __init__(self,s,bs):
        self.s,self.key,self.bs = s,"q4",bs
        self.at = AT[self.key]
        self.mlp = s.layers[self.at].mlp
        self.names,self.num = NAMES,len(NAMES)
        self.width = s.e+4
        self.h,self.t = s.e+1,s.e+2
        self.ix = ix = {k:j for j,k in enumerate(NAMES)}
        self.read = [ix[k] for k in READS]
        self.matched = self.read
        self.copy = {a:self.num+j for j,a in enumerate(self.matched)}
        self.count = self.num+len(self.matched)
        self.sham = [ix["sham_b"],ix["sham_d"]]
        self.anchor = [ix["n"],ix["edited"]]
        self.cross = {}
        self.donor = [ix[u] for u,v in ORDER]*2
        self.copies = [j for k,j in ix.items() if k.startswith("copy_")]
        self.source = [ix[NAMES[j].split("_")[-1][0]] for j in self.copies]
        self.dst = [ix[label("X"+p+"_keep",u,v)] for p in ("E","H") for u,v in ORDER]
        for indices in (self.dst,self.donor):
            indices[4:] = [j+self.count for j in indices[4:]]
        self.dest = {a:[ix[label(a,u,v)] for u,v in ORDER] for a in
                     [x+"_"+t for x in SOURCES for t in ["keep","reset"]]+["XE_full","ME_full"]}
        self.mask = {}

    def heads(self,i,dim,m,a):
        h = self.group(a[0].clone()).unflatten(-1,(-1,dim))
        if i not in self.mask:
            active = torch.zeros((len(self.read),1,self.width,16,1),device=h.device,dtype=torch.bool)
            for j,v in enumerate(READS.values()):
                which = SITES[self.key][i]
                if v=="all":
                    active[j,:,self.s.e:,which] = True
                elif v=="omit":
                    active[j,:,self.s.e:,which] = True
                    active[j,:,self.t] = False
                elif v=="T" or v==str(i):
                    active[j,:,self.t,which] = True
            self.mask[i] = active
        h[self.read] = torch.where(self.mask[i],h[[self.copy[k] for k in self.read]],h[self.read])
        self.no += 1
        return (h.flatten(-2).flatten(0,1),*a[1:])

    def at_e(self,x):
        # The first four destinations and donors use E and the next four H.
        z = x.reshape(self.count,self.bs,self.width,-1)
        return torch.cat((z[:,:,self.s.e],z[:,:,self.h]),dim=0)

    def router(self,m,a,z):
        a = self.at_e(z[2])
        b = self.at_e(z[1])
        self.ids,self.weights = a[self.dst],b[self.dst]

    def shared(self,m,a,z):
        x = self.at_e(z)[self.dst]
        if m is self.mlp.shared_expert:
            self.shared_write = x
        else:
            self.shared_gate = x

    def exchange(self,m,a,out):
        x,z = self.at_e(a[0]),self.at_e(out)
        # Columns.expert uses exactly one gather each for the recipients
        # and donors. Offset the H rows into the second half.
        change = self.expert(m,x,z)
        result = out.clone()
        writes = self.group(result)
        for field,indices in self.dest.items():
            source,when = field.split("_")
            if when=="reset" and self.step!=1 or when=="keep" and self.step==0:
                continue
            q = int(source[1]=="H")
            pos = self.h if q else self.s.e
            measured = self.dst[4*q:4*q+4]
            offset = q*self.count
            # R and E have the same sources under both histories.
            # H is shared between Keep and Reset when they first act.
            assert torch.equal(x[[j+offset for j in indices]],x[measured])
            writes[indices,:,pos] = change[4*q:4*q+4] if source[0]=="X" else z[self.donor[4*q:4*q+4]]
        if self.step==1:
            for t in EXTRA:
                if t.startswith("ME_"):
                    for u in ("m","r"):
                        writes[self.ix[label(t,u,"d")],:,self.s.e] = z[self.ix[u]]
            self.active = self.used.clone()
        self.ne += 1
        return result

    def run(self,part):
        s,n = self.s,len(part)
        rows_in = part+part[-1:]*(self.bs-n)
        facts = [[(d[j],d[k]) for d in rows_in] for j,k in [(0,1),(0,2),(3,5),(4,5)]]
        x = torch.stack([s.batch(f) for f in facts+[facts[0]]*(self.num-4)])
        x = torch.nn.functional.pad(x,(0,3),value=s.nl[0])
        self.nv = self.no = self.ne = 0
        ids,scores = [],[]
        with hooks() as add:
            self.install(add)
            for self.step in range(4):
                y = torch.cat((x,x[self.matched])).flatten(0,1)
                h = self.group(s.m.model(y,use_cache=False).last_hidden_state)
                z = h[:self.num,:,s.e+self.step].contiguous()
                if self.step==1:
                    z[self.copies] = z[self.source]
                logits = s.m.lm_head(z)
                assert not getattr(s.c,"final_logit_softcapping",None)
                assert torch.equal(logits[self.sham],logits[self.anchor])
                if self.step==1:
                    assert torch.equal(logits[self.copies],logits[self.source])
                if self.step<=1:
                    for a in SOURCES:
                        assert torch.equal(logits[self.dest[a+"_keep"]],logits[self.dest[a+"_reset"]])
                    for t in EXTRA:
                        for u in ("m","r"):
                            prior = "d" if t.endswith("omit") else "b"
                            j = self.ix[label(t.rsplit("_",1)[0],u,prior)]
                            assert torch.equal(logits[j],logits[self.ix[label(t,u,"d")]])
                if self.step==0:
                    for k in NAMES[7:]:
                        if "_full_" in k:
                            continue
                        before = READS.get(k,"off") in ("all","omit")
                        assert torch.equal(logits[self.ix[k]],logits[self.anchor[int(before)]])
                best = logits.argmax(-1)
                ids.append(best[:,:n])
                scores.append(logits[:,:n,s.digits+s.nl].float())
                if self.step<3:
                    x[:,:,s.e+self.step+1] = best
                del logits
        assert self.ne==4 and self.nv==self.no==8
        return dict(ids=torch.stack(ids,2).tolist(),scores=torch.stack(scores,2).tolist(),
                    used=self.active[:,:n].tolist())


@torch.inference_mode()
def main(bs,pilot=False):
    torch.set_float32_matmul_precision("highest")
    s = Model("q4")
    source = hashlib.sha256()
    for name in ("reset","reset_plan","columns","columns_plan","plan"):
        source.update((ROOT/(name+".py")).read_bytes())
    for tag,prefix in PROMPTS.items():
        set_prefix(s,prefix)
        trial = Reset(s,bs)
        items = rows()
        header = dict(key="q4",tag=tag,bs=bs,meta=s.meta(),rows=items,names=NAMES,
                      helpers=trial.matched,sites=SITES["q4"],source=trial.at)
        name = "reset_q4_"+tag
        file = DATA/(name+".json.gz")
        if not pilot and file.exists():
            continue
        stage = Resume(name+("_pilot" if pilot else ""),dict(header,signature=source.hexdigest()),["repeat","consensus"])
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
    main(int(sys.argv[1]),"--pilot" in sys.argv)
