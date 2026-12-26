"""Intervene at one position in a parenthesized expression, then generate freely."""
import gzip
import hashlib
import json
import sys
import time

import numpy as np
import torch

from subtotal_plan import DATA, ROOT, PREFIX, KEYS, CONTROL, SLOTS, EXAMPLE, cases, bank, strings, sources
from runtime import Model
from interchange import hooks
from batches import Resume


class Study:
    def __init__(self, key, bs, rows):
        s = self.s = Model(key)
        s.prefix = PREFIX
        assert not s.bos and len(s.layers) == 24
        self.prefix = s.encode(PREFIX)
        self.bs = bs
        self.m = len(SLOTS)
        self.start = len(self.prefix)
        self.B, self.R = self.start+3, self.start+4
        self.n = self.m*bs
        self.rows = rows
        self.strings = bank(rows)
        self.tokens = [self.encode(t) for t in self.strings]
        assert all(len(t) == self.R+1 for t in self.tokens)
        self.index = {k: i for i, k in enumerate(self.strings)}
        self.full = [strings(row) for row in rows]
        self.sources = [sources(row) for row in rows]
        self.controls = [[self.encode(x[k]) for x in self.full] for k in CONTROL]
        for j, v in enumerate(self.controls):
            assert all(len(q) == self.R+(1 if CONTROL[j].startswith("iso") else 3) for q in v)
        self.pre = self.extract()
        assert self.pre.shape[:3] == (24, len(self.strings), 2) and self.pre.dtype == torch.bfloat16
        self.bits = self.pre.contiguous().view(torch.uint16).cpu().numpy()
        self.meta = dict(meta=s.meta(), key=key, bs=bs, rows=rows, conditions=list(SLOTS),
                         controls=CONTROL, strings=self.strings, tokens=self.tokens,
                         hash=hashlib.sha256(self.bits.tobytes()).hexdigest())

    def encode(self, q):
        s = self.s
        parts = list(q[:4])+[q[4:6]]+list(q[6:])
        tokens = [s.encode(t) for t in parts]
        assert all(len(t) == 1 for t in tokens)
        row = self.prefix+[t[0] for t in tokens]
        assert row == s.encode(PREFIX+q)
        assert s.encode(PREFIX+q+"12\n") == row+s.digits[1:3]+s.nl
        return row

    def extract(self):
        # No final addend or following tokens exist in this forward pass.
        s = self.s
        x = torch.tensor(self.tokens, device="cuda")
        rec = [[] for _ in s.layers]
        with hooks() as add:
            for j, block in enumerate(s.layers):
                add(block, lambda mod, a, i=j: rec[i].append(a[0][:, -2:].clone()), pre=True)
            for part in x.split(self.bs):
                s.m.model(part, use_cache=False)
        pre = torch.stack([torch.cat(v) for v in rec])
        assert torch.isfinite(pre).all()
        for j, row in enumerate(self.tokens):
            for i, h in enumerate(row[-2:]):
                k = next(k for k, z in enumerate(self.tokens) if z[-2+i] == h)
                assert torch.equal(pre[0, j, i], pre[0, k, i])
        return pre

    def patched(self, j, indexes):
        pre = self.pre[j]
        ix = {k: torch.tensor([self.index[self.sources[r][k]] for r in indexes], device="cuda")
              for k in self.sources[0]}
        assert tuple(SLOTS) == ("last_p", "last_s", "close_p", "close_s", "delta_p", "delta_s", "reverse")
        swaps = torch.stack([pre[ix[t], 0] for t in ("mul", "add")])
        close = torch.stack([pre[ix[t], 1] for t in ("mul", "add", "reverse")])
        delta = torch.stack([pre[ix[t], 1] for t in ("iso_p", "iso_s")]).float()-pre[ix["iso"], 1].float()[None]

        def intervene(mod, a):
            z = a[0].clone().unflatten(0, (self.m, self.bs))
            assert torch.equal(z[:, :, self.R], z[:1, :, self.R].expand(self.m, -1, -1))
            z[:2, :, self.B] = swaps
            z[2:4, :, self.R] = close[:2]
            z[4:6, :, self.R] = (z[4:6, :, self.R].float()+delta).bfloat16()
            z[6, :, self.R] = close[2]
            return (z.flatten(0, 1), *a[1:])
        return intervene

    def batch(self, stage, start):
        s = self.s
        end = min(start+self.bs, len(self.rows))
        indexes = list(range(start, end))+[end-1]*(self.bs-(end-start))
        which = {"direct": list(range(7)), "flip": [7], "iso": [8, 9, 10]}
        conditions = which[stage] if stage in which else [0]*self.m
        choice = conditions+[conditions[-1]]*(self.m-len(conditions))
        ids = torch.tensor([self.controls[t][x] for t in choice for x in indexes], device="cuda")
        logits = []
        with hooks() as add:
            if stage not in which:
                add(s.layers[stage], self.patched(stage, indexes), pre=True)
            for _ in range(3):
                out = s.m(ids, logits_to_keep=1, use_cache=False).logits[:, -1]
                logits.append(out[:, s.digits+s.nl])
                ids = torch.cat([ids, out.argmax(-1, keepdim=True)], 1)

        def trim(a):
            return a.unflatten(0, (self.m, self.bs))[:len(conditions), :end-start]
        return dict(ids=trim(ids[:, -3:]).tolist(), scores=trim(torch.stack(logits, 1)).float().tolist())


@torch.inference_mode()
def main(key, bs, test=False):
    assert key in KEYS
    torch.set_float32_matmul_precision("highest")
    parts = cases()
    if test:
        parts = [EXAMPLE]+parts[-bs:]
    study = Study(key, bs, parts)
    tag = "subtotal_"+key
    signature = hashlib.sha256()
    for f in ("subtotal", "subtotal_plan", "panel_shift"):
        signature.update((ROOT/(f+".py")).read_bytes())
    stage = Resume(tag+("_pilot" if test else ""), dict(study.meta, version=signature.hexdigest()), [])
    rec = {}
    for layer in ("direct", "flip", "iso", *([0, 12, 23] if test else range(24))):
        groups = []
        for j in range(0, len(parts), bs):
            groups.append(stage(f"{layer}_{j}", lambda: study.batch(layer, j)))
        rec[str(layer)] = {k: np.concatenate([q[k] for q in groups], 1).tolist() for k in ("ids", "scores")}
        if layer == 0:
            for k in ("ids", "scores"):
                control, treated = rec["direct"][k], rec["0"][k]
                assert treated == [control[i] for i in [5, 6, 0, 0, 0, 0, 0]]
        print(tag, layer, len(parts), time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
    if test:
        print("pilot passed")
        return
    np.savez_compressed(DATA/(tag+".npz"), states=study.bits)
    out = DATA/(tag+".json.gz")
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(dict(study.meta, predictions=rec), separators=(",", ":"),
                                            allow_nan=False).encode(), mtime=0))
    tmp.replace(out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), "--pilot" in sys.argv)
