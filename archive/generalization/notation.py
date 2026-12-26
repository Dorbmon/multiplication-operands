"""Exchange a single value from an incomplete question or a non-arithmetic label."""
import gzip
import hashlib
import json
import sys
import time

import numpy as np
import torch
from notation_plan import MODELS, SOURCES, SETS, TIMES, DATA, ROOT, arms, cases, development, proposed
from runtime import Model
from interchange import hooks
from batches import Resume


class Study:
    def __init__(self, key, bs):
        s = self.s = Model(key)
        self.i, self.heads = MODELS[key]
        self.bs = bs
        self.att = s.layers[self.i].self_attn
        self.mod = self.att.v_norm if hasattr(self.att, "v_norm") else self.att.v_proj
        self.group = s.c.num_attention_heads//s.c.num_key_value_heads
        self.kv = self.heads[0]//self.group
        assert self.kv == self.heads[1]//self.group
        self.slice = slice(self.kv*self.att.head_dim, (self.kv+1)*self.att.head_dim)
        self.symbol_ids = {k: [self.symbol(t) for t in alphabet] for k, alphabet in SETS.items()}
        assert len(set(sum(self.symbol_ids.values(), []))) == 54
        assert self.symbol_ids["ascii"] == s.digits[1:]
        self.names = arms()
        self.header = dict(key=key, site=self.i, heads=self.heads, kv=self.kv, bs=bs, meta=s.meta(),
                           symbols=SETS, tokens=self.symbol_ids, names=self.names, times=TIMES,
                           sources=SOURCES, dev=development(), bank={}, provided={}, cases=cases())
        self.bank = {}
        self.calibrate()
        self.active = list(self.bank)
        assert self.names[3:5] == self.active[:2] == ["native", "native_one"]
        assert set(self.names) == set(self.active) | {"base", "target", "sham", *("plain_"+k for k in SETS)}
        names = self.names+["ref_"+k for k in self.active]
        self.B = len(names)
        self.slot = {k: i for i, k in enumerate(names)}
        self.edited = torch.tensor([self.slot[k] for k in self.active], device="cuda")
        self.reference = torch.arange(len(self.names), self.B, device="cuda")
        allow = torch.zeros((len(self.active), s.c.num_attention_heads), dtype=torch.bool, device="cuda")
        allow[:, self.heads[0]] = True
        allow[:, self.heads[1]] = torch.tensor([not k.endswith("_one") for k in self.active], device="cuda")
        self.allow = allow[:, None, None, :, None]
        self.values = torch.tensor(np.stack(list(self.bank.values())), dtype=torch.bfloat16, device="cuda")

    def symbol(self, raw):
        a = self.s.encode(raw)
        assert len(a) == 1, raw
        return a[0]

    def question(self, prefix, script, d):
        s = self.s
        source = prefix+SETS[script][d-1]
        row = s.encode(prefix)+[self.symbol_ids[script][d-1]]
        assert s.encode(source) == row and s.encode(source+"=") == row+s.encode("=")
        return row

    def extract(self, rows):
        # Physically truncate the source. Neither an answer nor even the
        # equals token following the multiplier enters the network.
        assert len(set(map(len, rows))) == 1
        out = []

        def observe(m, a, y):
            raw = y[:, -1].flatten(1)
            assert raw.shape[1] == self.s.c.num_key_value_heads*self.att.head_dim
            out.append(raw[:, self.slice].double().cpu().numpy())
        with hooks() as add:
            add(self.mod, observe)
            for j in range(0, len(rows), 29):
                token = torch.tensor(rows[j:j+29], dtype=torch.long, device="cuda")
                self.s.m.model(token, use_cache=False)
        x = np.concatenate(out, axis=0)
        assert x.shape == (len(rows), self.att.head_dim)
        return x

    def calibrate(self):
        s = self.s
        rows = [self.question(s.prefix+str(n)+"*", "ascii", d) for n in development() for d in range(1, 10)]
        assert len(rows) == 261 and all(len(q) == s.e for q in rows)
        values = self.extract(rows).reshape(29, 9, -1)
        self.header["dev_values"] = values.tolist()
        native = values.mean(0)
        self.bank.update(native=native, native_one=native)
        for source, intro in SOURCES.items():
            x = self.extract([self.question(intro, name, d) for name in SETS for d in range(1, 10)])
            for name, entry in zip(SETS, x.reshape(len(SETS), 9, -1)):
                k = source+"_"+name
                self.header["bank"][k] = entry.tolist()
                alternatives, _ = proposed(native, entry)
                self.bank.update({k+"_"+t: v for t, v in alternatives.items()})
                self.bank[k+"_one"] = entry
        for k, v in self.bank.items():
            a = torch.tensor(v, dtype=torch.bfloat16)
            self.header["provided"][k] = a.float().tolist()

    def grouped(self, y):
        return y.unflatten(0, (self.B, self.n))

    def set_value(self, mod, args, y):
        s = self.s
        z = self.grouped(y.clone()).flatten(3)
        assert z.shape[-1] == s.c.num_key_value_heads*self.att.head_dim
        old = z[self.reference, :, s.r]
        assert torch.equal(old, z[self.edited, :, s.r])
        z[self.edited, :, s.r, self.slice] = self.values[:, self.levels]
        z[self.slot["sham"], :, s.r] = z[self.slot["base"], :, s.r]
        return z.reshape_as(y)

    def restrict(self, mod, args):
        s = self.s
        z = self.grouped(args[0].clone()).unflatten(-1, (-1, self.att.head_dim))
        # Exact unedited twin at every head, on the actual history of each run.
        z[self.edited, :, :s.e] = z[self.reference, :, :s.e]
        y = torch.where(self.allow, z[self.edited, :, s.e:], z[self.reference, :, s.e:])
        z[self.edited, :, s.e:] = y
        return (z.flatten(-2).flatten(0, 1),)

    def generate(self, part):
        s = self.s
        self.n = len(part)
        self.levels = torch.tensor([d-1 for _, _, d in part], device="cuda")
        x = s.batch([(n, b) for n, b, d in part]).repeat(self.B, 1)
        block = self.grouped(x)
        block[self.slot["target"]] = s.batch([(n, d) for n, b, d in part])
        for k in SETS:
            rows = [self.question(TIMES+str(n)+"×", k, d)+s.encode("=") for n, b, d in part]
            assert all(len(r) == s.e+1 for r in rows)
            block[self.slot["plain_"+k]] = torch.tensor(rows, device="cuda")
        logits = []
        with hooks() as add:
            add(self.mod, self.set_value)
            add(self.att.o_proj, self.restrict, pre=True)
            for step in range(4):
                assert torch.equal(self.grouped(x)[self.edited], self.grouped(x)[self.reference])
                y = s.m(x, use_cache=False, logits_to_keep=1).logits[:, -1]
                w = self.grouped(y.argmax(-1))
                scores = self.grouped(y[:, s.digits+s.nl].float())
                assert torch.equal(w[0], w[2]) and torch.equal(scores[0], scores[2])
                logits.append(scores[:len(self.names)].tolist())
                w[self.reference] = w[self.edited]
                x = torch.cat((x, w.flatten()[:, None]), 1)
        ids = self.grouped(x)[:len(self.names), :, -4:]
        return dict(ids=ids.tolist(), scores=logits)


@torch.inference_mode()
def main(key, bs, pilot=False):
    torch.set_float32_matmul_precision("highest")
    study = Study(key, bs)
    rows = cases()
    if pilot:
        rows = rows[11:11+bs]+rows[-bs:]
    meta = study.header
    signature = hashlib.sha256()
    for n in ("notation", "notation_plan", "panel_shift"):
        signature.update((ROOT/(n+".py")).read_bytes())
    tag = "notation_"+key
    stage = Resume(tag+("_pilot" if pilot else ""), dict(meta, signature=signature.hexdigest()), [])
    groups = []
    for j in range(0, len(rows), bs):
        part = rows[j:j+bs]
        groups.append(stage(j, lambda: study.generate(part)))
        if j % (bs*10) == 0:
            print(tag, j, len(rows), time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
    if pilot:
        print("pilot passed", flush=True)
        return
    file = DATA/(tag+".json.gz")
    tmp = file.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(dict(meta, groups=groups), separators=(",", ":"),
                                            allow_nan=False, ensure_ascii=False).encode(), mtime=0))
    tmp.replace(file)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), "--pilot" in sys.argv)
