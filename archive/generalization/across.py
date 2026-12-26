"""Move a value from a shorter prefix to a longer equation with the same product."""
import gzip
import hashlib
import json
import sys
import time

import torch

from across_plan import SITES, ROOT, DATA, panel, bank, arms, mates
from runtime import Model
from interchange import hooks
from batches import Resume


class Study:
    def __init__(self, key, bs, rows, test):
        self.s = Model(key)
        self.bs = bs
        self.main, self.team, self.receiver = SITES[key]
        self.sites = [self.main, 31] if key == "q4" else [self.main]
        self.att = {i: self.s.layers[i].self_attn for i in self.sites}
        self.pos = {i: att.v_norm if hasattr(att, "v_norm") else att.v_proj for i, att in self.att.items()}
        self.names = arms(key)
        self.paired = mates(key)
        self.all = self.names+["ref_"+p for p in self.paired]
        self.ref = {t: j for j, t in enumerate(self.all)}
        self.r, self.e = self.s.r+1, self.s.e+1
        self.matches = torch.tensor([self.ref[k] for k in self.paired], device="cuda")
        self.twins = torch.arange(len(self.names), len(self.all), device="cuda")
        self.short = bank(key) if not test else [list(q) for q in sorted({(m, r) for n, b, m, d in rows for r in [b, d]})]
        self.idx = {tuple(q): i for i, q in enumerate(self.short)}
        self.src_bs = 76 if key == "q4" else 64
        self.data = dict(key=key, bs=bs, meta=self.s.meta(), sites=self.sites, team=self.team, relay=self.receiver,
                         cases=rows, bank=self.short, source_bs=self.src_bs, names=self.names, twins=self.paired)
        self.values = self.extract()
        self.data["values"] = {str(i): v.float().tolist() for i, v in self.values.items()}

    def extract(self):
        s = self.s
        rows = [s.encode(s.prefix+str(m)+"*"+str(d)) for m, d in self.short]
        assert not s.bos and all(len(x) == s.r+1 and x[-1] == s.digits[y[1]] for x, y in zip(rows, self.short))
        seq = torch.tensor(rows, device="cuda")
        cells = {i: [] for i in self.sites}
        with hooks() as add:
            for i in self.sites:
                add(self.pos[i], lambda m, a, h, i=i: cells[i].append(h[:, -1].clone()))
            for part in seq.split(self.src_bs):
                # End at R in both the tokens and the actual tensor supplied to the model.
                s.m.model(part, use_cache=False)
        result = {i: torch.cat(v) for i, v in cells.items()}
        for y in result.values():
            assert len(y) == len(self.short) and y.dtype == torch.bfloat16 and torch.isfinite(y).all()
        return result

    def grouped(self, x):
        return x.unflatten(0, (len(self.all), self.bs))

    def value(self, i, h):
        z = self.grouped(h.clone())
        p = self.ref
        new = self.values[i][self.d]
        if i == self.main:
            assert torch.equal(z[self.matches, :, self.r], z[self.twins, :, self.r])
            z[p["long"], :, self.r] = z[p["target"], :, self.r]
            z[p["identity"], :, self.r] = z[p["base"], :, self.r]
            z[p["short"], :, self.r] = new
            z[self.matches, :, self.r] = new[None]
            z[p["same"], :, self.r] = self.values[i][self.b]
        else:
            z[p["next"], :, self.r] = new
        if "both" in p:
            z[p["both"], :, self.r] = new
        return z.flatten(0, 1)

    def restrict(self, i, a):
        p = self.ref
        h = self.grouped(a[0].clone()).unflatten(-1, (-1, self.att[i].head_dim))
        # The edited value is invisible to all queries through R.
        rows = (["long", "identity", "short"]+self.paired if i == self.main else ["next"])
        if "both" in p:
            rows.append("both")
        for t in rows:
            h[p[t], :, :self.e] = h[p["base"], :, :self.e]
        if i == self.main:
            assert h.shape[-2] == self.s.c.num_attention_heads
            for t in self.paired:
                keep = self.team
                if t == "one":
                    keep = self.team[:1]
                elif t == "two":
                    keep = self.team[1:]
                others = self.team if t == "other" else [j for j in range(h.shape[-2]) if j not in keep]
                out = h[p[t]]
                ref = h[p["ref_"+t]]
                out[:, self.e:, others] = ref[:, self.e:, others]
                if t == "once":
                    out[:, self.e+1:] = ref[:, self.e+1:]
                if t == "later":
                    out[:, self.e] = ref[:, self.e]
        return (h.reshape_as(a[0]),)

    def clamp(self, module, args, y):
        z = self.grouped(y.clone())
        z[self.ref["held"], :, self.e:] = z[self.ref["ref_held"], :, self.e:]
        return z.flatten(0, 1)

    def generate(self, rows):
        s, p = self.s, self.ref
        count = len(rows)
        rows = rows+[rows[-1]]*(self.bs-count)
        self.d = torch.tensor([self.idx[m, d] for n, b, m, d in rows], device="cuda")
        self.b = torch.tensor([self.idx[m, b] for n, b, m, d in rows], device="cuda")

        def prompts(target):
            questions = [s.encode(s.prefix+str(n)+"*"+str(d if target else b)+"=") for n, b, m, d in rows]
            for q, (n, b, m, d) in zip(questions, rows):
                assert len(q) == self.e+1 and q[-2:] == [s.digits[d if target else b]]+s.encode("=")
                assert q == s.encode(s.prefix)+[s.digits[int(x)] for x in str(n)]+s.encode("*")+q[-2:]
            return torch.tensor(questions, device="cuda")
        x = prompts(False).repeat(len(self.all), 1)
        self.grouped(x)[p["target"]] = prompts(True)
        scores = []
        with hooks() as add:
            for i in self.sites:
                add(self.pos[i], lambda m, a, h, i=i: self.value(i, h))
                add(self.att[i].o_proj, lambda m, a, i=i: self.restrict(i, a), pre=True)
            add(s.layers[self.receiver].mlp, self.clamp)
            for step in range(5):
                assert torch.equal(self.grouped(x)[self.twins], self.grouped(x)[self.matches])
                logits = s.m(x, use_cache=False, logits_to_keep=1).logits[:, -1]
                ids = self.grouped(logits.argmax(-1))
                z = self.grouped(logits[:, s.digits+s.nl].float())
                assert torch.equal(ids[0], ids[2]) and torch.equal(z[0], z[2])
                if step == 0:
                    for a, b in (("team", "once"), ("base", "later")):
                        assert torch.equal(ids[p[a]], ids[p[b]]) and torch.equal(z[p[a]], z[p[b]])
                scores.append(z[:len(self.names), :count].tolist())
                ids[self.twins] = ids[self.matches]
                x = torch.cat((x, ids.flatten()[:, None]), 1)
        ids = self.grouped(x)[:len(self.names), :count, -5:]
        return dict(ids=ids.tolist(), scores=scores)


@torch.inference_mode()
def main(key, bs, test=False):
    torch.set_float32_matmul_precision("highest")
    rows = panel(key)
    if test:
        rows = rows[20:20+bs]+rows[-max(1, bs-1):]
    study = Study(key, bs, rows, test)
    sig = hashlib.sha256()
    for name in ("across", "across_plan", "panel_shift"):
        sig.update((ROOT/(name+".py")).read_bytes())
    tag = "across_"+key
    stage = Resume(tag+("_pilot" if test else ""), dict(study.data, signature=sig.hexdigest()), [])
    batches = []
    for j in range(0, len(rows), bs):
        batches.append(stage(j, lambda: study.generate(rows[j:j+bs])))
        if key == "q4" or j % (10*bs) == 0:
            print(tag, j, len(rows), time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
    if test:
        print("pilot passed", flush=True)
        return
    out = DATA/(tag+".json.gz")
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(dict(study.data, groups=batches), separators=(",", ":"),
                                            allow_nan=False).encode(), mtime=0))
    tmp.replace(out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), "--pilot" in sys.argv)
