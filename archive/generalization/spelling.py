"""Record 54 values in each of two full attention layers with no arithmetic prompt."""
import json
import sys
import numpy as np
import torch

from cross_words_plan import BLOCKS,DIM,GROUPS,KEYS,PREFIX_WORD,SETS,path,source
from runtime import Model
from interchange import hooks


@torch.inference_mode()
def main(key):
    assert key in KEYS
    torch.set_float32_matmul_precision("highest")
    s = Model(key)
    assert s.meta()==source(key)[2]["meta"]
    prefix = s.encode(PREFIX_WORD)
    tokens = {}
    for k,items in SETS.items():
        tokens[k] = []
        for t in items:
            v = s.encode(t)
            assert len(v)==1 and s.encode(PREFIX_WORD+t)==prefix+v
            tokens[k].extend(v)
    assert len(set(sum(tokens.values(),[])))==54 and tokens["ascii"]==s.digits[1:]
    x = torch.tensor([prefix+[i] for v in tokens.values() for i in v],device="cuda")
    values = {}
    with hooks() as add:
        for j in BLOCKS:
            def take(m,a,h,j=j):
                assert j not in values
                values[j] = h[:,-1].reshape(len(SETS),9,GROUPS,DIM).float().clone()
            add(s.layers[j].self_attn.v_proj,take)
        s.m.model(x,use_cache=False)
    assert list(values)==BLOCKS
    data = torch.stack(list(values.values()),1)
    assert torch.isfinite(data).all()
    meta = dict(key=key,meta=s.meta(),symbols=SETS,prefix=PREFIX_WORD,blocks=BLOCKS,tokens=tokens)
    dst = path(key)
    tmp = dst.with_suffix(".part.npz")
    np.savez_compressed(tmp,metadata=json.dumps(meta),values=data.cpu().numpy())
    tmp.replace(dst)
    print(key,list(data.shape),torch.cuda.max_memory_allocated()/2**30)


if __name__=="__main__":
    main(sys.argv[1])
