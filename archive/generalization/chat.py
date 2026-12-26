"""Depth and query restrictions using the frozen assistant turn templates."""
import gzip
import hashlib
import json
import sys
import time

import torch
from transformers import AutoTokenizer

from chat_plan import (CHAT, DATA, ROOT, INSTRUCTION, SITES, branches, locations,
                       sample, turns, windows, layout)
from runtime import Model, path_for
from batches import Resume
from interchange import Sweep, hooks


def validate(key,rows,items):
    folder = path_for(key)
    if key=="q4":
        folder /= "tokenizer-compat"
    token = AutoTokenizer.from_pretrained(folder,local_files_only=True)
    options = dict(add_generation_prompt=True,enable_thinking=False)
    if key=="q4":
        options["reasoning_effort"] = "off"
    end = "<turn|>" if key=="g4" else "<|im_end|>"
    first,times,rest,digits,stop = layout(key)
    assert token.convert_tokens_to_ids(end)==stop
    assert token.encode("0123456789",add_special_tokens=False)==digits
    seen = {}
    for (n,b,d),item in zip(rows,items,strict=True):
        for t,slot,answer in [(b,"start","base"),(d,"target","goal")]:
            if (n,t) not in seen:
                x = [dict(role="user",content=INSTRUCTION+f"{n}*{t}=")]
                seen[n,t] = token.apply_chat_template(x,tokenize=True,return_dict=False,**options)
            assert item[slot]==seen[n,t]
            assert item[answer]==token.encode(str(n*t)+end,add_special_tokens=False)
    return dict(options=options,end=end,sha256=hashlib.sha256((folder/"chat_template.jinja").read_bytes()).hexdigest())


class ChatTurn:
    def __init__(self,s,rows,items):
        self.model = s
        self.r,self.e,_ = windows(s.key)
        self.prefix = INSTRUCTION
        self.starts = {}
        for (n,b,d),x in zip(rows,items,strict=True):
            self.starts[n,b] = x["start"]
            self.starts[n,d] = x["target"]
        assert s.digits==layout(s.key)[3]

    def __getattr__(self,key):
        return getattr(self.model,key)

    def batch(self,pairs,continuations):
        data = []
        for pair,y in zip(pairs,continuations,strict=True):
            data.append(self.starts[pair]+[self.digits[int(j)] for j in str(y)])
        return torch.tensor(data,device="cuda")


class Windows(Sweep):
    def __init__(self,s,plans):
        super().__init__(s,plans)
        self.where = locations(s.key)
        self.skip = {k:[j for j in range(s.r+1,s.e+4) if j not in loc] for k,loc in self.where.items()}

    def ple_ids(self, module, args):
        # Qwen4 looks up n-grams independently of the residual stream.
        # The two native prompts under the target suffix differ only at R.
        ids = self.regroup(args[1])
        if self.current is None:
            assert torch.equal(ids[0,:,:self.r],ids[1,:,:self.r])
            assert torch.equal(ids[0,:,self.r+1:],ids[1,:,self.r+1:])
            assert (ids[0,:,self.r]!=ids[1,:,self.r]).all()
            self.start_ids = ids[0].clone()
            self.request_ids = ids[1].clone()
            return
        arms = [(j,k) for j,k in enumerate(self.current) if k in ("ngram","both_inputs")]
        if not arms:
            return
        ids = ids.clone()
        for j,k in arms:
            assert torch.equal(ids[j],self.start_ids)
            ids[j,:,self.r] = self.request_ids[:,self.r]
            assert torch.equal(ids[j],self.request_ids)
            self.visited.append(k)
        return (args[0],ids.flatten(0,1),*args[2:])

    def out_hook(self,m,a):
        if self.current is None:
            return super().out_hook(m,a)
        z = self.regroup(a[0])
        for j,e in self.ops["v"]:
            if e.when=="all" and e.heads is None:
                continue
            assert self.layer==SITES[self.s.key][0]==self.starts[self.current[j]]
            orig = self.saved["heads"]
            if e.when!="all":
                assert e.heads is None
                skip = self.skip[e.when]
                if skip:
                    z[j][:,skip] = orig[:,skip]
            else:
                hidden = self.sizes[self.layer]
                others = [q for q in range(self.heads[self.layer]) if q not in e.heads]
                z[j].unflatten(-1,(-1,hidden))[:,self.r+1:,others] = orig.unflatten(-1,(-1,hidden))[:,self.r+1:,others]
        return a

    def check(self,rows):
        if self.s.key=="q4":
            self.visited = []
            assert [i for i,l in enumerate(self.s.layers) if l.ple is not None]==[1]
            with hooks() as add:
                add(self.s.layers[1].ple,self.ple_ids,pre=True)
                res = self.run(rows)
            assert sorted(self.visited)==["both_inputs","ngram"]
            assert res["target"]==res["both_inputs"]
        else:
            res = self.run(rows)
            assert res["target"]==res["R0"]
        assert res["reference"]==res["identity"]==res["sham"]==res["pos_empty"]
        assert res["pos_ETPD"]==res["v"+str(SITES[self.s.key][0])]
        for name in ("clean","pos_D"):
            assert [y[0] for y in res[name][0]]==[y[0] for y in res["reference"][0]]
        return res


@torch.inference_mode()
def main(key,bs,pilot=False):
    assert key in CHAT
    s = Model(key)
    site = SITES[key][0]
    att = s.layers[site].self_attn
    h = att.o_proj.in_features//att.head_dim
    ops = branches(key,len(s.layers),h)
    for split in ["dev","test"]:
        stem = f"chat_{key}_{split}"
        path = DATA / (stem+".json.gz")
        if path.exists() and not pilot:
            continue
        rows = [list(t) for t in sample(split)]
        items = turns(key,rows)
        meta = validate(key,rows,items)
        turn = ChatTurn(s,rows,items)
        engine = Windows(turn,ops)
        output = dict(key=key,split=split,bs=bs,pairs=rows,turns=items,template=meta,
                      meta={**s.meta(),"prefix":INSTRUCTION,"bos":[],"turn_stop":layout(key)[-1]},
                      heads=engine.heads,plans={k:[vars(t) for t in v] for k,v in ops.items()})
        sha = hashlib.sha256((ROOT/"chat.py").read_bytes()+(ROOT/"chat_plan.py").read_bytes()).hexdigest()
        cache = Resume(stem,dict(output,code=sha),["plans","scoring"])
        output.update(ids={},digit_logits={})
        for off in range(0,len(rows),bs):
            part = rows[off:off+bs]
            run = lambda:engine.check(part)
            out = run() if pilot else cache(off,run)
            for k,(a,b) in out.items():
                output["ids"].setdefault(k,[]).extend(a)
                output["digit_logits"].setdefault(k,[]).extend(b)
            print(stem,off,len(rows),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
            if pilot:
                print("clean",out["clean"][0],"target",out["target"][0],flush=True)
                return
        temp = path.with_suffix(".tmp")
        temp.write_bytes(gzip.compress(json.dumps(output,separators=(",",":"),allow_nan=False).encode(),mtime=0))
        temp.replace(path)


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),"pilot" in sys.argv)
