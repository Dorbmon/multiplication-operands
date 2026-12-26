"""Scale learned on ordinary development activations, then frozen across tests."""
import hashlib
import sys
import time

import numpy as np
import torch

from transport import (FORMATS, ROOT, FrozenRead, Model, Resume, SITES, comparison_rows, hooks,
                       lookups, pack, source, write)
from native_plan import cases
from scales import METHODS, conditions, setup


class Calibrated:
    context = FrozenRead.context
    tokens = FrozenRead.tokens
    group = FrozenRead.group

    def __init__(self, s):
        self.s = s
        self.order, self.gains, self.rules = setup(s.key)
        start, end, left, right = SITES[s.key]
        self.layers = range(start, end+1)
        self.att = s.layers[start].self_attn
        self.heads = self.att.o_proj.in_features//self.att.head_dim
        pair = [left, right]
        all_heads = list(range(self.heads))
        self.sites = dict(pair=pair, table=pair, live=[], rest=[k for k in all_heads if k not in pair],
                          first=[left], second=[right], all=all_heads)
        assert s.prefix == FORMATS["original"][0]
        tab = lookups(s, 90)[start]["right"]
        self.right = tab.bfloat16()
        self.constant = tab.mean(0).bfloat16()
        self.columns = {}
        weights = np.empty((128, s.layers[end].mlp.down_proj.out_features))
        for i in self.layers:
            ix = self.order[:, 0] == i
            self.columns[i] = torch.as_tensor(self.order[ix, 1], device="cuda")
            w = s.layers[i].mlp.down_proj.weight.index_select(1, self.columns[i])
            weights[ix] = w.float().T.cpu().numpy()
        # The Gram matrix gives every projected error without releasing a
        # checkpoint slice. Compute it on the exact bfloat16 weights.
        self.gram = weights @ weights.T
        assert np.linalg.eigvalsh(self.gram)[0] > 0

    def configure(self, kind):
        self.kind = kind
        self.arms = conditions(kind)
        self.count = len(self.arms)
        self.ix = {k: j for j, k in enumerate(self.arms)}
        self.rows = cases() if kind == "native" else comparison_rows()
        self.replaced = []
        self.data = {}
        head = np.zeros((self.count, self.heads), dtype=bool)
        h = np.arange(self.count)
        idx = np.zeros(self.count, dtype=int)
        sign = np.ones(self.count, dtype=int)
        for j, (label, (mode, ref, pred)) in enumerate(self.arms.items()):
            head[j, self.sites[mode]] = True
            if mode not in ("live", "table"):
                self.replaced.append(j)
            if ref:
                h[j] = self.ix[ref]
            if pred:
                idx[j] = 1+METHODS.index(pred)
                if label.startswith("minus_"):
                    sign[j] = -1
        self.selected = torch.tensor(head, device="cuda")[:, None, :, None]
        self.take = torch.tensor(h, device="cuda")
        n, b, *d = (np.asarray(self.rows)-([10, 1] if kind == "native" else [10, 1, 1])).T
        def forecast(x):
            if kind == "native":
                return x[n, b]
            return x[n, d[0]] - x[n, b]
        stack = np.stack([np.zeros((len(n), 128))]+[forecast(self.rules[m]) for m in METHODS])
        for i in self.layers:
            table = stack[:, :, self.order[:, 0] == i]
            self.data[i] = torch.tensor(table[idx]*sign[:, None, None], device="cuda", dtype=torch.float32)

    def identical(self, q):
        assert torch.equal(q[0], q[2]) and torch.equal(q[1], q[3])

    def change(self, m, args, value):
        z = self.group(value.clone())
        v = z.flatten(3)
        assert v.data_ptr() == z.data_ptr()
        r = v[:, :, self.s.r]
        assert torch.equal(r, r[:1].expand_as(r))
        if self.kind == "native":
            r[self.replaced] = self.constant
            r[self.ix["table"]] = self.right[self.digits]
        else:
            r[self.replaced] = self.right[self.digits]
        self.identical(r)
        return z.flatten(0, 1)

    def fix(self, m, args):
        z = self.group(args[0].clone()).unflatten(-1, (self.heads, self.att.head_dim))
        i = self.s.e
        z[1:, :, :i] = z[:1, :, :i]
        z[1:, :, i+1:] = z[:1, :, i+1:]
        z[:, :, i] = torch.where(self.selected, z[:, :, i], z[0, :, i])
        self.identical(z)
        return (z.flatten(-2).flatten(0, 1),)

    def channels(self, i, args):
        z = self.group(args[0].clone())
        values = z[:, :, self.s.e]
        self.identical(values)
        idx = self.columns[i]
        block = values.index_select(-1, idx)
        ref = block.index_select(0, self.take)
        delta = self.data[i][:, self.start:self.start+self.n]
        values[:, :, idx] = (ref.float()+delta).bfloat16()
        self.identical(values)
        # Save the two observations in acquisition order, before any formula.
        self.obs[i] = block[:2].float()
        return (z.flatten(0, 1),)

    def trial(self, start):
        self.start = start
        rows = self.rows[start:start+3]
        self.n = len(rows)
        assert self.n == 3 and self.count*self.n == 90
        s = self.s
        self.digits = torch.tensor([r[-1]-1 for r in rows], device="cuda")
        suffix = [s.digits[1], s.digits[2]]
        x = torch.tensor([self.tokens(n, b)+suffix for n, b, *_ in rows], device="cuda")
        assert x.shape[1] == s.e+3
        self.obs = {}
        with hooks() as add:
            add(source(self.att), self.change)
            add(self.att.o_proj, self.fix, pre=True)
            for i in self.layers:
                add(s.layers[i].mlp.down_proj, lambda m, args, i=i: self.channels(i, args), pre=True)
            z = s.m.model(x.repeat(self.count, 1), use_cache=False).last_hidden_state
            logits = self.group(s.m.lm_head(z[:, s.e].contiguous()))
        self.identical(logits)
        ordered = torch.empty((2, self.n, 128), device="cuda")
        for i, part in self.obs.items():
            ordered[:, :, self.order[:, 0] == i] = part
        return dict(ids=logits.argmax(-1).tolist(), scores=logits[:, :, s.digits].float().tolist(),
                    channels=pack(ordered))


@torch.inference_mode()
def main(key, tags):
    torch.set_float32_matmul_precision("highest")
    s = Model(key)
    runner = Calibrated(s)
    signature = hashlib.sha256()
    for f in ("digit_rule/calibrate", "digit_rule/scales", "digit_rule/native_plan",
              "digit_rule/native_report", "digit_rule/transport", "digit_rule/transport_plan",
              "digit_rule/algebra", "digit_rule/factors", "digit_rule/causal", "digit_rule/edits",
              "isolated/run", "isolated/merge", "isolated/design", "expert/plan"):
        signature.update((ROOT.parent / (f + ".py")).read_bytes())
    for kind in ("native", "transfer"):
        runner.configure(kind)
        for tag in tags or list(FORMATS):
            if tag == "pilot":
                for fmt in FORMATS:
                    runner.context(fmt)
                    runner.trial(0)
                    runner.trial(len(runner.rows)-3)
                    print("pilot passed", fmt, kind, torch.cuda.max_memory_allocated()/2**30, flush=True)
                continue
            runner.context(tag)
            label = "scale_" + key + "_" + tag + "_" + kind
            if (ROOT / "data" / (label + ".json.gz")).is_file():
                continue
            out = dict(meta=s.meta(), operator=runner.op, cases=runner.rows, arms=runner.arms, bs=3,
                       order=runner.order.tolist(), gram=runner.gram.tolist(),
                       gains={k: x.tolist() for k, x in runner.gains.items()})
            stage = Resume(label, dict(out, code=signature.hexdigest()),
                           ["fixed_input", "fixed_plan", "repeat", "scoring", "matched"])
            out["parts"] = []
            for i in range(0, len(runner.rows), 3):
                out["parts"].append(stage(i, lambda: runner.trial(i)))
                if i % 90 == 0:
                    print(label, i, len(runner.rows), time.ctime(), torch.cuda.max_memory_allocated()/2**30,
                          flush=True)
            write(label, out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
