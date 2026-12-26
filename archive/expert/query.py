"""Move an MLP write from the first to the second decision in Qwen2.5."""
from functools import partial
import gzip
import hashlib
import json
import sys
import time

import torch

from columns_plan import DATA, PROMPTS, ROOT, rows
from query_plan import LAYERS, NAMES, REGIONS, specification
from batches import Resume
from interchange import hooks
from repeat import set_prefix
from runtime import Model


class Study:
    def __init__(self,s,bs):
        self.s = s
        self.bs = bs
        self.n = len(NAMES)
        self.h = s.e+1
        self.spec = specification()
        self.actions = {}
        ix = NAMES.index
        # Helpers carry the exact generated history of each d arm.
        edits = [("edited","all"),("sham_d","all")]
        for name,(site,donor,when) in self.spec.items():
            if when!="off":
                edits.append((name,when))
            for block in REGIONS.get(site,[site]):
                label = "M"+str(block) if isinstance(block,int) else block
                self.actions.setdefault(label,[]).append((ix(name),ix(donor)))
        self.actions = {k:tuple(map(list,zip(*v))) for k,v in self.actions.items()}
        self.rows = [ix(k) for k,_ in edits]
        self.size = self.n+len(edits)
        assert s.c.num_attention_heads==14 and len(s.layers)==24
        self.take = torch.zeros(len(edits),1,4,14,1,device="cuda",dtype=torch.bool)
        for j,(_,when) in enumerate(edits):
            heads = {"H7":[7],"H8":[8]}.get(when,[7,8])
            steps = {"omit":[0,1,3],"all":[0,1,2,3]}.get(when,[2])
            for t in steps:
                self.take[j,0,t,heads] = True

    def group(self,x):
        return x.unflatten(0,(self.size,self.bs))

    def value(self,m,a,out):
        v = self.group(out.clone())
        assert torch.equal(v[self.rows],v[self.n:])
        v[self.n:,:,self.s.r] = v[1,:,self.s.r].clone()
        self.calls += 1
        return v.flatten(0,1)

    def attention(self,m,a):
        x = self.group(a[0].clone()).unflatten(-1,(14,-1))
        r = self.s.e
        x[self.rows,:,r:] = torch.where(self.take,x[self.n:,:,r:],x[self.rows,:,r:])
        self.calls += 1
        return (x.flatten(-2).flatten(0,1),*a[1:])

    def change(self,k,m,a,out):
        h = self.group(out.clone())
        i,j = self.actions[k]
        h[i,:,self.h] = h[j,:,self.h]
        if k=="M20":
            i,j = self.actions["E"]
            h[i,:,self.s.e] = h[j,:,self.s.e]
        self.calls += 1
        return h.flatten(0,1)

    def subset(self,k,m,a):
        h = self.group(a[0].clone())
        i,j = self.actions[k]
        if k=="A22":
            y = h.unflatten(-1,(14,-1))
            for head in (0,4,6):
                y[i,:,self.h,head] = y[j,:,self.h,head]
        else:
            assert k=="channel" and h.size(-1)==4864
            h[i,:,self.h,3533] = h[j,:,self.h,3533]
        self.calls += 1
        return (h.flatten(0,1),*a[1:])

    def run(self,part):
        s = self.s
        n = len(part)
        data = part+part[-1:]*(self.bs-n)
        prompt = [s.batch([(r[j],r[k]) for r in data]) for j,k in ((0,1),(0,2),(3,5),(4,5))]
        x = torch.stack(prompt+[prompt[0]]*(self.n-4))
        # The only filler is newline outside the visible causal history.
        x = torch.nn.functional.pad(x,(0,3),value=s.nl[0])
        values,ids = [],[]
        self.calls = 0
        with hooks() as add:
            add(s.layers[16].self_attn.v_proj,self.value)
            add(s.layers[16].self_attn.o_proj,self.attention,pre=True)
            for i in LAYERS:
                add(s.layers[i].mlp,partial(self.change,"M"+str(i)))
            add(s.layers[20],partial(self.change,"post20"))
            add(s.layers[22].self_attn.o_proj,partial(self.subset,"A22"),pre=True)
            add(s.layers[22].mlp.down_proj,partial(self.subset,"channel"),pre=True)
            add(s.layers[23],partial(self.change,"copy"))
            for step in range(4):
                batch = torch.cat([x,x[self.rows]]).flatten(0,1)
                z = self.group(s.m.model(batch,use_cache=False).last_hidden_state)[:self.n,:,s.e:]
                if step:
                    assert torch.equal(z[:,:,:step],prior)
                prior = z[:,:,:step+1].clone()
                logits = s.m.lm_head(z[:,:,step].contiguous())
                assert torch.equal(logits[[0,4]],logits[[5,6]])
                if step==1:
                    i,j = self.actions["copy"]
                    assert torch.equal(logits[i],logits[j])
                pred = logits.argmax(-1)
                values.append(logits[:,:n,s.digits+s.nl].float())
                ids.append(pred[:,:n])
                if step<3:
                    x[:,:,s.e+step+1] = pred
                del logits
        assert self.calls==4*(len(LAYERS)+6)
        return dict(ids=torch.stack(ids,2).tolist(),scores=torch.stack(values,2).tolist())


@torch.inference_mode()
def main(bs,pilot=False):
    torch.set_float32_matmul_precision("highest")
    s = Model("q25")
    sha = hashlib.sha256()
    for k in ("plan","columns_plan","query_plan","query"):
        sha.update((ROOT/(k+".py")).read_bytes())
    items = rows()
    for tag,prompt in PROMPTS.items():
        name = "query_q25_"+tag
        path = DATA/(name+".json.gz")
        if path.exists() and not pilot:
            continue
        set_prefix(s,prompt)
        study = Study(s,bs)
        header = dict(bs=bs,tag=tag,meta=s.meta(),names=NAMES,spec=study.spec,inputs=items)
        stage = Resume(name,dict(header,source=sha.hexdigest()),["repeat"])
        parts = []
        for j in range(0,len(items),bs):
            run = lambda:study.run(items[j:j+bs])
            parts.append(run() if pilot else stage(j,run))
            print(name,j,len(items),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
            if pilot:
                break
        if not pilot:
            tmp = path.with_suffix(".part")
            tmp.write_bytes(gzip.compress(json.dumps(dict(header,parts=parts),
                            separators=(",",":"),allow_nan=False).encode(),mtime=0))
            tmp.replace(path)


if __name__=="__main__":
    main(int(sys.argv[1]),"--pilot" in sys.argv)
