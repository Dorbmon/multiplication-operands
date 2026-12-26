"""Check the bfloat16 reconstruction and save its operand-independent state."""
import sys
from pathlib import Path

import numpy as np
import torch

from settings import ROOT, DATA, TAGS, trial, write, development, test, grid
sys.path.insert(0, str(ROOT/"calculator"))
from later import Restricted
from upper import Model, metadata, prepare


@torch.inference_mode()
def capture(tag):
    old = trial(tag)
    source = Model(old["prefix"])
    bs = old["bs"]
    c = Restricted(source, prepare(source), bs)
    assert c.chosen == ((11,), (10, 11), (7,))
    cfg = source.m.config
    assert cfg.hidden_size == 896 and cfg.rms_norm_eps == 1.e-6
    assert cfg.num_attention_heads == 14 and cfg.num_key_value_heads == 2
    assert cfg.intermediate_size == 4864 and cfg.num_hidden_layers == 24
    assert cfg.tie_word_embeddings and cfg.hidden_act == "silu"
    heads = tuple(map(tuple, old["plans"]["constant"]["heads"]))
    out = dict(meta=metadata(), tag=tag, prefix=source.prefix, eps=cfg.rms_norm_eps,
               reads=c.chosen, heads=heads, bs=bs)
    assert out["meta"] == old["meta"]
    for name, items in (("dev", development()), ("test", test()), ("all", grid())):
        y = c.restrict(items, bs, heads, mode="average")
        out[name] = y
        if name == "test":
            assert y == old["ids"]["constant"]
    # None of these arrays contains a joint lookup indexed by n and b.
    export = {k: t for k, t in c.bank.items() if k in ("base", "T", "R", "pair", "digit")
              or k.startswith("history") or k.startswith("token")}
    export["cos"], export["sin"] = c.rope
    for j in range(17, 24):
        export["neutral"+str(j)] = torch.cat([c.constant["average", "a", j, i] for i in range(4)])
    assert all(t.dtype == torch.bfloat16 for t in export.values())
    part = DATA/("constants_"+tag+"_tmp.npz")
    np.savez_compressed(part, **{k: t.float().cpu().numpy() for k, t in export.items()})
    part.replace(DATA/("constants_"+tag+".npz"))
    write("reference_"+tag, out)
    print(tag, "native reconstruction verified", torch.cuda.max_memory_allocated()/2**30, flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:] or TAGS:
        capture(tag)
        torch.cuda.empty_cache()
