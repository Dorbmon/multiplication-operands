"""Leading digits of intact equations with the conditional read removed or restored."""
import hashlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from transport import FrozenRead, pack
from causal import BACKGROUNDS, Merges, Model, ROOT, Resume, SITES, hooks, lookups, source, write
from native_plan import cases, channel_order, conditions, estimates
from transport_plan import FORMATS


def reference(s, tables, rule, layers, channels):
    """Compute absolute gates and up activations, auditing all differences."""
    bs = 54 if s.key == "q25" else 48
    capture = Merges(s, BACKGROUNDS["small"], bs, tables)
    bank = capture.trace(capture.tables()["mean"])
    z = np.empty((10, 128))
    for i in rule.blocks:
        mlp = s.layers[i].mlp
        inputs = bank[i]["z"].float()
        g = mlp.act_fn(F.linear(inputs, mlp.gate_proj.weight.float()))
        u = F.linear(inputs, mlp.up_proj.weight.float())
        for k, v in (("g", g), ("u", u)):
            assert np.array_equal((v[1:] - v[0]).cpu().numpy(), rule.raw[k+str(i)])
        act = (g*u)[:, channels[layers == i]]
        z[:, layers == i] = torch.cat([act[:1], act[91:]]).cpu().numpy()
    return z


class Ordinary:
    context = FrozenRead.context
    tokens = FrozenRead.tokens
    group = FrozenRead.group

    def __init__(self, s):
        self.s = s
        start, _, left, right = SITES[s.key]
        self.att = s.layers[start].self_attn
        self.heads = self.att.o_proj.in_features // self.att.head_dim
        self.arms = conditions()
        self.ix = {name: i for i, name in enumerate(self.arms)}
        self.count = len(self.arms)
        assert s.prefix == FORMATS["original"][0]
        tables = lookups(s, 90)
        digit = tables[start]["right"]
        self.mean = digit.mean(0).bfloat16()
        self.digit = digit.bfloat16()
        rule, ids, layers, channels, groups = channel_order(s.key)
        self.layers = rule.blocks
        self.order = list(map(list, zip(layers.tolist(), channels.tolist())))
        self.z = reference(s, tables, rule, layers, channels)
        preds = estimates(rule, ids, layers, self.z[0], self.z[1:])
        h = list(range(self.heads))
        pair = [left, right]
        head_sets = dict(live=[], pair=pair, table=pair, first=[left], second=[right],
                         rest=[v for v in h if v not in pair], all=h)
        active = np.zeros((self.count, self.heads), dtype=bool)
        self.changed = []
        ids = np.arange(self.count)[:, None].repeat(128, axis=1)
        values = np.zeros((self.count, 810, 128), dtype=np.float32)
        for j, (name, (mode, ref, pred, group)) in enumerate(self.arms.items()):
            active[j, head_sets[mode]] = True
            if mode not in ("live", "table"):
                self.changed.append(j)
            if ref:
                chosen = groups[group]
                ids[j, chosen] = self.ix[ref]
                if pred:
                    sign = -1 if ref == "live" else 1
                    values[j][:, chosen] = sign * preds[pred].reshape(810, -1)[:, chosen]
        self.keep = torch.tensor(active, device="cuda")[:, None, :, None]
        self.channels = {}
        self.take = {}
        self.move = {}
        for i in self.layers:
            ix = layers == i
            self.channels[i] = torch.tensor(channels[ix], device="cuda")
            self.take[i] = torch.tensor(ids[:, ix], device="cuda")
            self.move[i] = torch.tensor(values[:, :, ix], device="cuda")

    def values(self, m, args, value):
        z = self.group(value.clone())
        x = z.flatten(3)
        assert x.data_ptr() == z.data_ptr()
        v = x[:, :, self.s.r]
        assert torch.equal(v, v[0].expand_as(v))
        v[self.changed] = self.mean
        v[self.ix["table"]] = self.digit[self.b-1]
        assert torch.equal(v[1], self.mean.expand_as(v[1]))
        assert torch.equal(v[self.ix["sham_live"]], v[0])
        return z.flatten(0, 1)

    def compare(self, v):
        assert torch.equal(v[0], v[self.ix["sham_live"]])
        assert torch.equal(v[1], v[self.ix["sham_mean"]])

    def heads_at_equals(self, m, args):
        z = self.group(args[0].clone()).unflatten(-1, (self.heads, self.att.head_dim))
        pos = self.s.e
        assert pos == z.size(2)-1
        z[1:, :, :pos] = z[:1, :, :pos]
        z[:, :, pos] = torch.where(self.keep, z[:, :, pos], z[0, :, pos])
        self.compare(z)
        return (z.flatten(-2).flatten(0, 1),)

    def change(self, i, args):
        z = self.group(args[0].clone())
        x = z[:, :, self.s.e]
        self.compare(x)
        cols = self.channels[i]
        f = x.index_select(-1, cols)
        self.obs[str(i)] = pack(f[:2])
        data = f.gather(0, self.take[i][:, None].expand(-1, self.n, -1)).float()
        data += self.move[i].index_select(1, self.rows)
        x[:, :, cols] = data.bfloat16()
        self.compare(x)
        for j, name in enumerate(("restore_all", "hold_all")):
            assert torch.equal(x[self.ix[name]].index_select(-1, cols), f[j])
        return (z.flatten(0, 1),)

    def trial(self, part):
        self.n = len(part)
        s = self.s
        n, self.b = torch.tensor(part, device="cuda").T
        self.rows = (n-10)*9+self.b-1
        self.obs = {}
        x = torch.tensor([self.tokens(*row) for row in part], device="cuda").repeat(self.count, 1)
        with hooks() as add:
            add(source(self.att), self.values)
            add(self.att.o_proj, self.heads_at_equals, pre=True)
            for i in self.layers:
                add(s.layers[i].mlp.down_proj, lambda m, a, i=i: self.change(i, a), pre=True)
            z = s.m.model(x, use_cache=False).last_hidden_state
            logits = self.group(s.m.lm_head(z[:, -1].contiguous()))
            self.compare(logits)
        return dict(ids=logits.argmax(-1).tolist(), scores=logits[:, :, s.digits].float().tolist(),
                    channels=self.obs)


@torch.inference_mode()
def main(key, batch, tags):
    torch.set_float32_matmul_precision("highest")
    s = Model(key)
    engine = Ordinary(s)
    rows = cases()
    signature = hashlib.sha256()
    for item in ("digit_rule/native", "digit_rule/native_plan", "digit_rule/algebra",
                 "digit_rule/transport", "digit_rule/transport_plan", "digit_rule/factors",
                 "digit_rule/causal", "digit_rule/edits", "isolated/run", "isolated/merge",
                 "isolated/design", "expert/plan"):
        signature.update((ROOT.parent / (item + ".py")).read_bytes())
    for fmt in tags or list(FORMATS):
        if fmt == "pilot":
            for tag in FORMATS:
                engine.context(tag)
                engine.trial(rows[72:72+batch])
                engine.trial(rows[-1:])
                print("pilot passed", tag, torch.cuda.max_memory_allocated()/2**30, flush=True)
            continue
        engine.context(fmt)
        label = "native_" + key + "_" + fmt
        if (ROOT / "data" / (label + ".json.gz")).is_file():
            continue
        out = dict(meta=s.meta(), operator=engine.op, order=engine.order, reference=engine.z.tolist(),
                   cases=rows, arms=engine.arms, bs=batch)
        stage = Resume(label, dict(out, code=signature.hexdigest()),
                       ["fixed_input", "fixed_plan", "repeat", "scoring", "matched"])
        out["parts"] = []
        for i in range(0, len(rows), batch):
            out["parts"].append(stage(i, lambda: engine.trial(rows[i:i+batch])))
            if i % (10*batch) == 0:
                print(label, i, len(rows), time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
        write(label, out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
