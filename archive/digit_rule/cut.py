"""Separate feedback via attention, the MLP and the residual skip at block 20."""
import hashlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from transport import (FORMATS, ROOT, FrozenRead, Model, Resume, comparison_rows, hooks,
                       pack, write)
from cut_plan import FORMULAS, PATHS, conditions


class Cut(FrozenRead):
    def __init__(self, s):
        assert s.key == "q25"
        super().__init__(s, 54, conditions())
        # Preserve the 96 physical rows per prompt of TRANSPORT, including
        # the two controls. Identical histories may share a reference row.
        self.count = 96
        self.ids = {path: [self.index[path+"_"+k] for k in FORMULAS] for path in PATHS}
        self.last = self.selected[20][self.groups[20]["selected"]]
        assert [len(m["selected"]) for m in self.sets.values()] == [8, 7, 28, 40, 45]
        self.weights = {}
        for i in range(16, 20):
            mask = self.groups[i]["selected"]
            w = s.layers[i].mlp.down_proj.weight
            self.weights[i] = w.index_select(1, self.selected[i][mask]).float()
            self.gather[i][self.index["observed_early"], mask] = self.index["read"]
            for t in range(16, 19):
                if i > t:
                    j = self.index["through"+str(t)]
                    self.gather[i][j] = j
                    self.mask[i][j] = 0

    def twins(self, z):
        if self.twins_ix is None:
            # At step zero all recipients have an identical prompt.
            return z[self.num:self.num+1].expand(self.num-2, -1, -1, -1, -1)
        return z[self.num:][self.twins_ix, self.batch_ix]

    def advance(self, x, ids):
        y = torch.cat([x, ids.reshape(-1, 1)], 1)
        group = self.group(y)
        active = group[2:self.num]
        held = group[self.num:]
        if y.shape[1] == self.s.e+5:
            return y
        history = active[:, :, self.s.e+1:].cpu().numpy()
        rev = []
        for j in range(self.n):
            _, first, idx = np.unique(history[:, j], axis=0, return_index=True, return_inverse=True)
            assert len(first) <= len(held), "more distinct histories than reference rows"
            held[:len(first), j] = active[first, j]
            rev.append(idx.reshape(-1))
        self.twins_ix = torch.tensor(np.stack(rev, axis=1), device=y.device)
        assert torch.equal(active, held[self.twins_ix, self.batch_ix])
        return y

    def prepare(self, inputs):
        super().prepare(inputs)
        self.twins_ix = None
        self.batch_ix = torch.arange(self.n, device=inputs.device)
        # Gather only the formula changes, before bfloat16 rounding against any baseline.
        amounts = [self.index[v+"_early"] for v in FORMULAS if v != "length"]
        d = sum(F.linear(self.adjustments[i][amounts][:, :, self.groups[i]["selected"]], w)
                for i, w in self.weights.items())
        full, add, mixed, other = d.unbind()
        assert torch.allclose(full, add+mixed, atol=2e-5, rtol=2e-5)
        scale = full.norm(dim=-1, keepdim=True)/add.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        self.delta = torch.stack([full, add, scale*add, mixed, other])
        self.summary = {}

    def intervene_channels(self, i, args):
        z, = super().intervene_channels(i, args)
        if i != self.end:
            return (z,)
        x = self.group(z)[:, :, self.s.e]
        early = x[self.index["estimate_early"]]
        ref = x[self.index["later"]]
        for tag, fixed, live in (("fix_", ref, early), ("copy_", early, ref)):
            ix = [self.index[tag + k] for k in ("all", "selected", "rest")]
            for j in ix:
                assert torch.equal(x[j], live)
            x[ix[0]] = fixed
            x[ix[1]][:, self.last] = fixed[:, self.last]
            x[ix[2]] = fixed
            x[ix[2]][:, self.last] = live[:, self.last]
        read = x[self.index["read"]]
        last = x[self.index["read_last"]]
        assert torch.equal(last, early)
        last[:, self.last] = read[:, self.last]
        if "final" not in self.summary:
            selected = lambda v: v[:, self.last].float()
            self.summary["final"] = pack(selected(early) - selected(ref))
        return (z,)

    def after19(self, module, args, out):
        y = self.group(out.clone())
        z = y[:, :, self.s.e]
        j = self.ids["after19"]
        a = self.index["no_later"]
        clean = z[0].float()
        assert torch.equal(z[j], z[0].expand_as(z[j]))
        assert torch.equal(z[a], z[0])
        z[j] = (clean + self.delta).bfloat16()
        z[a] = z[j[0]]
        if "geometry" not in self.summary:
            changes = [z[self.index[k]].float()-clean for k in ("estimate_early", "read")]
            terms = torch.stack([*changes, *self.delta])
            # Per-row Gram matrices suffice for comparisons among displacements.
            gram = torch.einsum("ibd,jbd->bij", terms, terms)
            self.summary["geometry"] = pack(gram)
        return y.flatten(0, 1)

    def before20(self, module, args):
        # In Qwen2 the layer refers to the same post-attention tensor as
        # both the residual and the normalization input. Supply a separate
        # copy to the normalization while editing the skip by reference.
        x, = args
        skip = self.group(x)[:, :, self.s.e]
        normalized = x.clone()
        feed = self.group(normalized)[:, :, self.s.e]
        norm, bypass, both = (self.ids[k] for k in ("norm", "skip", "both"))
        for which in (norm, bypass, both):
            assert torch.equal(skip[which], skip[0].expand_as(skip[which]))
        new = (skip[0].float()+self.delta).bfloat16()
        feed[norm] = new
        feed[both] = new
        skip[bypass] = new
        skip[both] = new
        self.old = skip[0].clone()
        self.new = new
        return (normalized,)

    def pre_add(self, module, args, out):
        z = self.group(out)[:, :, self.s.e]
        norm, bypass, both = (self.ids[k] for k in ("norm", "skip", "both"))
        assert torch.equal(z[norm], z[both])
        assert torch.equal(z[bypass], z[0].expand_as(z[bypass]))
        self.response = z[norm].clone()
        self.initial = z[0].clone()

    def after20(self, module, args, out):
        y = self.group(out.clone())
        z = y[:, :, self.s.e]
        assert torch.equal(z[0], self.old+self.initial)
        assert torch.equal(z[self.ids["norm"]], self.old+self.response)
        assert torch.equal(z[self.ids["skip"]], self.new+self.initial)
        assert torch.equal(z[self.ids["both"]], self.new+self.response)
        js = self.ids["after20"]
        assert torch.equal(z[js], z[0].expand_as(z[js]))
        z[js] = (z[0].float()+self.delta).bfloat16()
        return y.flatten(0, 1)

    def trial(self, part):
        s = self.s
        with hooks() as add:
            add(s.layers[19], self.after19)
            add(s.layers[20].post_attention_layernorm, self.before20, pre=True)
            add(s.layers[20].mlp, self.pre_add)
            add(s.layers[20], self.after20)
            record = super().trial(part)
        assert record["logits"][self.index["no_later"]] == record["logits"][self.index["after19_estimate"]]
        record.update(self.summary)
        return record


@torch.inference_mode()
def main(key, batch, tags):
    torch.set_float32_matmul_precision("highest")
    s = Model(key)
    engine = Cut(s)
    rows = comparison_rows()
    signature = hashlib.sha256()
    for f in ("digit_rule/cut", "digit_rule/cut_plan", "digit_rule/transport", "digit_rule/transport_plan",
              "digit_rule/factors", "digit_rule/causal", "digit_rule/edits", "isolated/run", "isolated/merge",
              "isolated/design", "expert/plan"):
        signature.update((ROOT.parent / (f + ".py")).read_bytes())
    for tag in tags or list(FORMATS):
        if tag == "pilot":
            for fmt in FORMATS:
                engine.context(fmt)
                pilot = engine.trial(rows[:batch])
                if fmt == "original" and batch == 4:
                    from edits import read_record
                    ref = read_record("transport_q25_original")
                    assert ref["parts"][0]["channels"] == pilot["channels"]
                    for field in ("ids", "logits"):
                        base = dict(zip(ref["arms"], ref["parts"][0][field]))
                        out = dict(zip(engine.arms, pilot[field]))
                        assert all(base[k] == out[k] for k in set(out) & set(base))
                    print("matched previous responses", flush=True)
                engine.trial(rows[-1:])
                print("pilot passed", fmt, torch.cuda.max_memory_allocated()/2**30, flush=True)
            continue
        engine.context(tag)
        label = "cut_" + key + "_" + tag
        if (ROOT / "data" / (label + ".json.gz")).is_file():
            continue
        out = dict(meta=s.meta(), operator=engine.op, cases=rows, arms=engine.arms, bs=batch,
                   masks=engine.sets, right={i: z.tolist() for i, (_, _, z) in engine.tables.items()})
        stage = Resume(label, dict(out, code=signature.hexdigest()),
                       ["fixed_input", "fixed_plan", "repeat", "scoring", "matched"])
        out["parts"] = []
        for i in range(0, len(rows), batch):
            out["parts"].append(stage(i, lambda: engine.trial(rows[i:i+batch])))
            if i % (10 * batch) == 0:
                print(label, i, len(rows), time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
        write(label, out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
