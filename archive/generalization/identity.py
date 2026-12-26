"""Recombine two sources across layers, with the same target value sent to one read."""
import gzip
import hashlib
import json
import sys
import time

import torch

from identity_plan import ALL, DEPTH, LABEL, DATA, ROOT, hypotheses, rows, select
from across_plan import SITES
from runtime import Model
from interchange import hooks
from batches import Resume


class Exchange:
    def __init__(self, s, bs, mode, trial):
        self.s, self.bs = s, bs
        assert s.key in LABEL and len(s.layers) == DEPTH and not s.bos
        self.r, self.e = s.r+1, s.e+1
        self.read, pair, _ = SITES[s.key]
        self.att = s.layers[self.read].self_attn
        self.test = mode != "screen"
        self.selected = (self.read if trial else select(s.key)) if self.test else None
        self.masks = hypotheses(mode, self.selected)
        self.names = ["base", "alt", "goal", "zero", "full", *self.masks]
        if self.test:
            self.names += ["pair_"+k for k in self.masks]
        self.work = self.names+(["ref_"+k for k in self.masks] if self.test else [])
        self.table = [0, ALL, *self.masks.values()]
        if self.test:
            self.table += list(self.masks.values())*2
        assert len(self.table) == len(self.work)-3
        self.bits = torch.tensor([[(m >> i) & 1 for m in self.table] for i in range(DEPTH)], device="cuda")
        self.start, self.end = 5, len(self.names)
        self.n = len(self.masks)
        self.rest = [h for h in range(s.c.num_attention_heads) if h not in pair]

    def grouped(self, x):
        return x.unflatten(0, (len(self.work), self.bs))

    def choose(self, i, inputs):
        y = inputs[0]
        # R is freshly assigned in every block, for unedited controls as well.
        # Earlier tokens and the unmodified references remain untouched.
        x = self.grouped(y)
        old = x[:2, :, self.r].clone()
        x[3:, :, self.r] = old[self.bits[i]]
        return inputs

    def value(self, mod, args, out):
        y = self.grouped(out.clone())
        y[self.start:self.end, :, self.r] = y[2, :, self.r].clone()
        return y.flatten(0, 1)

    def restrict(self, m, inputs):
        a = inputs[0]
        z = self.grouped(a.clone()).unflatten(-1, (self.s.c.num_attention_heads, self.att.head_dim))
        # Only the reads up to and including R need restoration for the full edit.
        # Their values are taken from the exact origin or alternative at this block.
        z[self.start:self.end, :, :self.e] = z[:2, :, :self.e].clone()[self.bits[self.read, 2:2+self.end-self.start]]
        if self.test:
            other = z[self.end:]
            pair = z[self.end-self.n:self.end]
            pair[:, :, self.e:, self.rest] = other[:, :, self.e:, self.rest]
        return (z.reshape_as(a), *inputs[1:])

    def input(self, part, j):
        s = self.s
        batch = []
        for row in part:
            raw = str(row[0])+"*"+str(row[j])+"="
            q = s.encode(s.prefix+raw)
            assert q == s.encode(s.prefix)+[s.digits[int(t)] for t in raw[:3]]+s.encode("*")+[s.digits[row[j]]]+s.encode("=")
            assert len(q) == self.e+1
            batch.append(q)
        return torch.tensor(batch, device="cuda")

    def batch(self, part):
        s = self.s
        count = len(part)
        part = part+[part[-1]]*(self.bs-count)
        v = self.input(part, 1)
        x = v.repeat(len(self.work), 1)
        self.grouped(x)[1] = self.input(part, 2)
        self.grouped(x)[2] = self.input(part, 3)
        data = []
        with hooks() as add:
            for i, layer in enumerate(s.layers):
                add(layer, lambda mod, a, i=i: self.choose(i, a), pre=True)
            add(getattr(self.att, "v_norm", self.att.v_proj), self.value)
            add(self.att.o_proj, self.restrict, pre=True)
            for j in range(5):
                if self.test:
                    assert torch.equal(self.grouped(x)[-self.n:], self.grouped(x)[-2*self.n:-self.n])
                out = s.m(x, use_cache=False, logits_to_keep=1).logits[:, -1]
                ids = self.grouped(out.argmax(-1))
                z = self.grouped(out[:, s.digits+s.nl].float())
                assert torch.equal(ids[:2], ids[3:5]) and torch.equal(z[:2], z[3:5])
                data.append(z[:self.end, :count].tolist())
                if self.test:
                    ids[-self.n:] = ids[-2*self.n:-self.n]
                x = torch.cat([x, ids.flatten()[:, None]], 1)
        return dict(ids=self.grouped(x)[:self.end, :count, -5:].tolist(), scores=data)


@torch.inference_mode()
def main(mode, bs, trial=False, key="q25"):
    torch.set_float32_matmul_precision("highest")
    s = Model(key)
    job = Exchange(s, bs, mode, trial)
    panel = rows(mode)
    if trial:
        panel = panel[:bs]+panel[-max(1, bs-1):]
    info = dict(meta=s.meta(), mode=mode, cases=panel, masks=job.masks, chosen=job.selected,
                bs=bs, names=job.names, work=job.work)
    tag = LABEL[key]+"_"+mode
    sig = hashlib.sha256()
    for name in ("identity", "identity_plan", "across_plan", "panel_shift"):
        sig.update((ROOT/(name+".py")).read_bytes())
    stage = Resume(tag+("_pilot" if trial else ""), dict(info, signature=sig.hexdigest()), [])
    batches = []
    for j in range(0, len(panel), bs):
        batches.append(stage(j, lambda: job.batch(panel[j:j+bs])))
        if j % (5*bs) == 0:
            print(tag, j, len(panel), time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
    if trial:
        print("pilot passed")
        return
    file = DATA/(tag+".json.gz")
    tmp = file.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(dict(info, data=batches), separators=(",", ":"),
                                            allow_nan=False).encode(), mtime=0))
    tmp.replace(file)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), "--pilot" in sys.argv, "q35s" if "--q35s" in sys.argv else "q25")
