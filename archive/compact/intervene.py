"""Conditional paths between the same channels in ordinary equations."""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "digit_rule"))
from transport import FrozenRead, pack
from causal import Model, Resume, hooks, lookups, source
sys.path.insert(0, str(Path(__file__).resolve().parent))
from inside_plan import (ARMS, FORMATS, FORMULA, GEOMETRY, KINDS, RELAY, SITES,
                         cases, comparison_rows, design)
from plan_compact import DATA, ROOT, coordinates
from capture import norm_parameters


def save(tag, result):
    import gzip
    import json
    p = DATA/(tag+".json.gz")
    tmp = p.with_suffix(".part")
    tmp.write_bytes(gzip.compress(json.dumps(result, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
    tmp.replace(p)


class Paths:
    context = FrozenRead.context
    tokens = FrozenRead.tokens
    group = FrozenRead.group

    def __init__(self, s):
        self.s = s
        self.first, self.last, h, k = SITES[s.key]
        self.att = s.layers[self.first].self_attn
        self.nheads = self.att.o_proj.in_features // self.att.head_dim
        self.count, self.n = len(ARMS), 3
        self.ix = {k: j for j, k in enumerate(ARMS)}
        self.masks, self.rules = design(s.key)
        self.layers = list(self.masks["128"])
        self.columns, self.inputs, self.params = {}, {}, {}
        self.relay = [self.ix[n] for n in RELAY]
        self.analytic = [self.ix[n] for n in FORMULA]
        self.measured = [self.ix[n] for n in GEOMETRY if n not in FORMULA]
        self.freeze = [self.ix[n] for n in ARMS if not self.rules[n]["live"]]
        first = torch.zeros(self.count, self.nheads, dtype=torch.bool)
        for name in ARMS:
            first[self.ix[name], self.rules[name]["heads"]] = True
        both = first[1].clone()
        assert both.sum() == 2 and both[h] and both[k]
        self.change = torch.stack([both & ~first, first]).cuda()
        codes = lookups(s, 90)[self.first]["right"]
        self.right = codes.bfloat16()
        self.mean = codes.mean(0).bfloat16()
        for i in self.layers:
            layer = s.layers[i]
            mlp = layer.mlp
            width = mlp.down_proj.in_features
            keep = np.zeros((self.count, width), dtype=bool)
            for j, name in enumerate(ARMS):
                subset = self.rules[name]["columns"][str(i)]
                if subset == "all":
                    keep[j] = True
                elif subset == "except":
                    keep[j] = True
                    keep[j, self.masks["128"][i]] = False
                elif subset != "none":
                    keep[j, self.masks[subset][i]] = True
            chosen = torch.tensor(self.masks["128"][i], device="cuda")
            self.columns[i] = chosen
            self.inputs[i] = torch.tensor(keep, device="cuda")[:, None, :]
            gain, eps = norm_parameters(s, layer.post_attention_layernorm)
            self.params[i] = (mlp.gate_proj.weight[chosen].float(), mlp.up_proj.weight[chosen].float(),
                              mlp.down_proj.weight[:, chosen].float(), gain.float(), eps)

    def check(self, v):
        assert torch.equal(v[:2], v[2:4])

    def source_at_r(self, m, args, value):
        z = self.group(value.clone())
        t = z.flatten(3)
        assert t.data_ptr() == z.data_ptr()
        r = t[:, :, self.s.r]
        assert torch.equal(r, r[:1].expand_as(r))
        original = r[self.live].clone()
        r[:] = self.mean if self.kind == "native" else self.right[self.codes]
        r[self.live] = original
        return z.flatten(0, 1)

    def choose_heads(self, m, args):
        z = self.group(args[0].clone()).unflatten(-1, (self.nheads, self.att.head_dim))
        e = self.s.e
        original = z[self.live].clone()
        head = self.change[1-self.live][:, None, :, None]
        z[:, :, :e] = original[:, :e]
        z[:, :, e+1:] = original[:, e+1:]
        z[:, :, e] = torch.where(head, z[:, :, e], original[:, e])
        self.check(z)
        return (z.flatten(-2).flatten(0, 1),)

    def read(self, m, args, out):
        z = self.group(out)[:, :, self.s.e]
        self.check(z)
        self.delta = (z[1].float()-z[0].float()).repeat(len(FORMULA), 1, 1)

    def attention(self, m, args, out):
        v = out[0] if isinstance(out, tuple) else out
        changed = self.group(v.clone())
        e = self.s.e
        changed[self.freeze, :, e] = changed[0, :, e]
        self.check(changed[:, :, e])
        value = changed.flatten(0, 1)
        return (value, *out[1:]) if isinstance(out, tuple) else value

    def compute(self, i, x):
        # Three independent recurrence variants, in the original width.
        g, u, w, gain, eps = self.params[i]
        base = x.float()
        z = torch.cat([base[None], base[None]+self.delta])
        denom = torch.rsqrt((z*z).mean(-1, keepdim=True)+eps)
        denom[2] = denom[0]  # second formula uses the reference denominator
        a = z*denom*gain
        gate, up = F.silu(F.linear(a, g)), F.linear(a, u)
        act = gate*up
        change = act[1:]-act[0]
        change[2] -= (gate[3]-gate[0])*(up[3]-up[0])
        self.delta = self.delta+F.linear(change, w)
        self.predicted[i] = change

    def before_norm(self, i, args):
        # Modify the copy seen by the receiving MLP only. The residual
        # bypass stays at its actual value, including all upstream changes.
        z = self.group(args[0].clone())
        x = z[:, :, self.s.e]
        self.check(x)
        assert torch.equal(x[self.analytic], x[0].expand_as(x[self.analytic]))
        self.compute(i, x[0])
        if i == self.last:
            for name, src in (("cut_first", [self.first]), ("cut_all", self.layers[:-1])):
                j = self.ix[name]
                delta = sum(self.writes[l][j] for l in src)
                x[j] = (x[j].float()-delta).bfloat16()
            # The only preceding MLP path is the direct edge. Use the exact
            # baseline, avoiding rounding residue in this negative control.
            x[self.ix["strict_cut"]] = x[0]
        return (z.flatten(0, 1),)

    def channels(self, i, args):
        z = self.group(args[0].clone())
        x = z[:, :, self.s.e]
        x[:] = torch.where(self.inputs[i], x, x[0])
        self.check(x)
        values = x[:, :, self.columns[i]].float()
        self.observed[i] = values[self.measured]-values[0]
        return (z.flatten(0, 1),)

    def mlp(self, i, out):
        y = self.group(out)[:, :, self.s.e].float()
        self.check(y)
        self.writes[i] = y-y[0]
        if i == self.last:
            assert torch.equal(y[self.ix["strict_cut"]], y[0])

    def post(self, i, out):
        z = self.group(out.clone())
        x = z[:, :, self.s.e]
        self.check(x)
        if i == self.first:
            x[self.relay] = (x[0].float()+self.writes[i][self.relay]).bfloat16()
        if i == self.last:
            assert torch.equal(x[self.analytic], x[0].expand_as(x[self.analytic]))
            x[self.analytic] = (x[0].float()+self.delta).bfloat16()
            self.shift = x.float()-x[0].float()
        return z.flatten(0, 1)

    def final(self, m, args):
        # A second readout sends the last response directly to the final
        # norm. Freeze only the upper writes, keeping the residual change.
        z = self.group(args[0])[:, :, self.s.e]
        self.check(z)
        self.fixed = (z[0].float()+self.shift).bfloat16().flatten(0, 1)
        assert torch.equal(self.fixed[:self.n], z[0])

    def trial(self, rows):
        s = self.s
        self.observed, self.predicted, self.writes = {}, {}, {}
        self.codes = torch.tensor([c[-1]-1 for c in rows], device="cuda")
        assert len(rows) == 3
        x = torch.tensor([self.tokens(n, b)+[s.digits[1], s.digits[2]] for n, b, *_ in rows], device="cuda")
        assert x.shape == (3, s.e+3)
        with hooks() as add:
            add(source(self.att), self.source_at_r)
            add(self.att.o_proj, self.choose_heads, pre=True)
            add(self.att.o_proj, self.read)
            for i in self.layers:
                layer = s.layers[i]
                if i != self.first:
                    a = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
                    add(a, self.attention)
                add(layer.post_attention_layernorm, lambda m, a, i=i: self.before_norm(i, a), pre=True)
                add(layer.mlp.down_proj, lambda m, a, i=i: self.channels(i, a), pre=True)
                add(layer.mlp, lambda m, a, z, i=i: self.mlp(i, z))
                add(layer, lambda m, a, z, i=i: self.post(i, z))
            add(s.m.model.norm, self.final, pre=True)
            output = s.m.model(x.repeat(self.count, 1), use_cache=False).last_hidden_state
        changes = torch.cat([torch.cat([self.observed[i], self.predicted[i]]) for i in self.layers], dim=2)
        assert changes.shape == (len(GEOMETRY), self.n, 128)
        result = dict(channels=pack(changes))
        for label, h in (("active", output[:, s.e].contiguous()), ("direct", s.m.model.norm(self.fixed))):
            scores = self.group(s.m.lm_head(h))
            self.check(scores)
            result[label] = dict(ids=scores.argmax(-1).tolist(), logits=scores[:, :, s.digits].float().tolist())
        for field in ("ids", "logits"):
            assert result["active"][field][0] == result["direct"][field][0]
        return result


@torch.inference_mode()
def main(key, tags):
    torch.set_float32_matmul_precision("highest")
    s = Model(key)
    engine = Paths(s)
    signature = hashlib.sha256()
    for f in ("compact/inside_plan", "compact/intervene", "compact/capture", "compact/plan_compact",
              "digit_rule/native_plan", "digit_rule/transport_plan", "digit_rule/transport",
              "digit_rule/factors", "digit_rule/edits", "isolated/design", "expert/plan"):
        signature.update((ROOT.parent / (f + ".py")).read_bytes())
    for kind in KINDS:
        engine.kind = kind
        engine.live = 1 if kind == "native" else 0
        rows = cases() if kind == "native" else comparison_rows()
        for tag in tags or list(FORMATS):
            if tag == "pilot":
                for fmt in FORMATS:
                    engine.context(fmt)
                    engine.trial(rows[:3])
                    engine.trial(rows[-3:])
                    print("pilot passed", fmt, kind, torch.cuda.max_memory_allocated()/2**30, flush=True)
                continue
            engine.context(tag)
            label = "paths_" + key + "_" + tag + "_" + kind
            if (DATA / (label + ".json.gz")).is_file():
                continue
            out = dict(meta=s.meta(), operator=engine.op, cases=rows, arms=engine.rules, bs=3,
                       order=coordinates(engine.masks["128"]).tolist(), geometry=GEOMETRY)
            staged = Resume(label, dict(out, code=signature.hexdigest()),
                            ["fixed_input", "fixed_plan", "repeat", "scoring", "matched"])
            out["parts"] = []
            for i in range(0, len(rows), 3):
                out["parts"].append(staged(i, lambda: engine.trial(rows[i:i+3])))
                if i % 90 == 0:
                    print(label, i, len(rows), time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
            save(label, out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
