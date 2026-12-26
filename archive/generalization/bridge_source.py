"""Take pre-answer values in two models, with no answer or other suffix at the inputs."""
import json
import sys
import time
import numpy as np
import torch
from tokenizers import Tokenizer
from bridge_plan import (BLOCKS, DIM, GROUPS, KEYS, PREFIX_WORD, inputs, path_for_source, select)
from runtime import Model, path_for
from interchange import hooks


def alphabet():
    tok = [Tokenizer.from_file(str(path_for(k)/"tokenizer.json")) for k in KEYS]
    a,b = [t.get_vocab() for t in tok]
    words = select({w:i for w,i in a.items() if b.get(w)==i})
    for t in tok:
        base = t.encode(PREFIX_WORD,add_special_tokens=False).ids
        for w,i in words:
            assert t.encode(PREFIX_WORD+w,add_special_tokens=False).ids==base+[i]
    return words


@torch.inference_mode()
def main(key,batch):
    assert key in KEYS
    torch.set_float32_matmul_precision("highest")
    words = alphabet()
    s = Model(key)
    dst = path_for_source(key)
    meta = dict(key=key,meta=s.meta(),blocks=BLOCKS,input=inputs(),alphabet=words,
                word_prefix=PREFIX_WORD,batch=batch)
    table = s.batch(inputs())[:,:s.r+1].contiguous()
    alpha = torch.tensor([s.encode(PREFIX_WORD)+[i] for w,i in words],device="cuda")
    assert torch.equal(table[:,-1],torch.tensor(s.digits[1:]*29,device="cuda"))
    out = {}
    for name,seq in [("native",table),("words",alpha)]:
        saved = []
        for j,part in enumerate(seq.split(batch)):
            take = {}
            with hooks() as add:
                for i in BLOCKS:
                    att = s.layers[i].self_attn
                    assert not hasattr(att,"v_norm") and att.head_dim==DIM
                    def save(m,a,y,i=i):
                        assert i not in take
                        take[i] = y[:,-1].reshape(len(part),GROUPS,DIM).float().clone()
                    add(att.v_proj,save)
                s.m.model(part,use_cache=False)
            assert list(take)==BLOCKS
            saved.append(torch.stack(list(take.values())).cpu())
            print(key,name,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        out[name] = torch.cat(saved,dim=1).numpy()
    tmp = dst.with_suffix(".part.npz")
    np.savez_compressed(tmp,metadata=json.dumps(meta),**out)
    tmp.replace(dst)


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]))
