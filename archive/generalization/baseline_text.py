"""Generate clean continuations of each possible first digit for the baseline controls."""
import gzip
import json
import sys
import time

import torch
from baseline_plan import DATA, READ, design, load, variants
from short_sequence import followup_model


@torch.inference_mode()
def main(key):
    assert key in READ
    source = load(key)
    torch.set_float32_matmul_precision("highest")
    s = followup_model(key)
    assert source["meta"]==s.meta()
    rows = sorted({q[:2] for q in design()["questions"]})
    assert len(rows)==144
    batch = source["bs"]*(len(variants(key))+2)
    bs = batch//11
    ids,score = [],[]
    for j in range(0,len(rows),bs):
        part = rows[j:j+bs]
        base = s.batch(part)
        n = len(base)
        group = lambda a:a[:11*n].unflatten(0,(11,n))
        x = torch.cat([base.repeat(11,1),base[:1].repeat(batch-11*n,1)])
        vals = []
        for step in range(4):
            z = s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1]
            vals.append(group(z[:,s.digits+s.nl].float()))
            next_token = z.argmax(-1)
            if step==0:
                assert torch.equal(group(z),group(z)[:1].expand_as(group(z)))
                group(next_token)[1:] = torch.tensor(s.digits,device=x.device)[:,None]
            x = torch.cat([x,next_token[:,None]],1)
        ids.append(group(x[:,-4:]))
        score.append(torch.stack(vals,2))
        print(key,j,len(rows),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    data = dict(meta=s.meta(),batch=batch,rows=rows,key=key,ids=torch.cat(ids,1).tolist(),
                scores=torch.cat(score,1).tolist())
    path = DATA/("baseline_text_"+key+".json.gz")
    tmp = path.with_suffix(".part")
    tmp.write_bytes(gzip.compress(json.dumps(data,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    tmp.replace(path)


if __name__=="__main__":
    main(sys.argv[1])
