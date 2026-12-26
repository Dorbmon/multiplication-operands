"""Evaluate the unchanged single-input tables on new prompts and complete answers."""
import base64
import hashlib
import sys
import time

import numpy as np
import torch

from causal import Model, ROOT, SITES, Resume, hooks, lookups, models, operand_tables, source, write
from transport_plan import FORMATS, comparison_rows, conditions, prior_masks


def pack(values):
    """Lossless storage for observed channel differences, little-endian float32."""
    a = values.contiguous().cpu().float().numpy().astype("<f4", copy=False)
    return base64.b64encode(a.tobytes()).decode("ascii")


class FrozenRead:
    def __init__(self, s, bs, arms=None):
        self.s = s
        start, self.end, h, k = SITES[s.key]
        self.att = s.layers[start].self_attn
        self.heads = self.att.o_proj.in_features // self.att.head_dim
        self.selected_heads = [h, k]
        # Do all table computation before setting a new recipient context.
        assert s.prefix == FORMATS["original"][0]
        self.right = lookups(s, 90)[start]["right"].bfloat16()
        self.sets = prior_masks(s.key)
        union = {i: {"128": v["union"]} for i, v in self.sets.items()}
        self.tables = operand_tables(s, "original", bs, union)
        self.arms = conditions() if arms is None else arms
        self.index = {name: i for i, name in enumerate(self.arms)}
        self.num = len(self.arms)
        self.count = self.num + (self.num - 2)
        self.selected = {}
        self.gather = {}
        self.mask = {}
        self.groups = {}
        self.use = {}
        self.messages = {}
        # An edited arm has a synchronized no-edit twin, with the same
        # history. Use the twin's head output wherever the mask is false.
        modes = [v[0] for v in list(self.arms.values())[2:]]
        self.at_e = self.make_mask([v in ("all", "initial", "natural") for v in modes])
        self.later = self.make_mask([v in ("all", "later", "natural") for v in modes])
        for i, sets in self.sets.items():
            columns = sets["union"]
            self.selected[i] = torch.tensor(columns, device="cuda", dtype=torch.long)
            self.groups[i] = {}
            for name, ids in sets.items():
                self.groups[i][name] = np.isin(columns, ids)
            # Gather from current, original or read branch before a
            # formula-based adjustment. Only columns of the union move.
            ids = np.arange(self.num)[:, None].repeat(len(columns), axis=1)
            which = np.zeros_like(ids)
            methods = [(None, 0)]
            for arm, (_, op, group, formula) in self.arms.items():
                if not op or (op == "last" and i != self.end) or (op == "early" and i == self.end):
                    continue
                pos = self.index[arm]
                keep = self.groups[i][group]
                ids[pos, keep] = self.index["read"] if op in ("copy", "subtract") else 0
                if formula:
                    tag = (formula if formula != "adjusted" else formula + "_" + group,
                           -1 if op == "subtract" else 1)
                    if tag not in methods:
                        methods.append(tag)
                    which[pos, keep] = methods.index(tag)
            self.gather[i] = torch.as_tensor(ids, device="cuda")
            self.mask[i] = torch.as_tensor(which, device="cuda")
            self.use[i] = methods
            for name in ("selected", "variance"):
                self.groups[i][name] = torch.tensor(self.groups[i][name], device="cuda")

    def make_mask(self, enabled):
        mask = torch.zeros(len(enabled), 1, 1, self.heads, 1, dtype=torch.bool)
        mask[:, 0, 0, self.selected_heads, 0] = torch.tensor(enabled)[:, None]
        return mask.cuda()

    def group(self, x):
        return x.unflatten(0, (self.count, self.n))

    def intervene_value(self, m, args, value):
        s = self.s
        z = self.group(value.clone())
        f = z.flatten(3)
        assert f.data_ptr() == z.data_ptr()
        ordinary = f[0, :, s.r].clone()
        f[2:self.num, :, s.r] = self.digit
        f[self.index["natural"], :, s.r] = f[1, :, s.r]
        assert torch.equal(f[0, :, s.r], ordinary)
        assert torch.equal(f[self.index["read"], :, s.r], self.digit)
        return z.flatten(0, 1)

    def twins(self, z):
        return z[self.num:]

    def advance(self, x, ids):
        ids[self.num:] = ids[2:self.num]
        return torch.cat([x, ids.reshape(-1, 1)], 1)

    def intervene_heads(self, m, args):
        pos = self.s.e
        z = self.group(args[0].clone()).unflatten(-1, (self.heads, self.att.head_dim))
        edits = z[2:self.num]
        ref = self.twins(z)
        edits[:, :, :pos] = ref[:, :, :pos]
        edits[:, :, pos:pos+1] = torch.where(self.at_e, edits[:, :, pos:pos+1], ref[:, :, pos:pos+1])
        if z.shape[2] > pos + 1:
            edits[:, :, pos+1:] = torch.where(self.later, edits[:, :, pos+1:], ref[:, :, pos+1:])
        assert torch.equal(edits[self.index["sham"] - 2], ref[self.index["sham"] - 2])
        return (z.flatten(-2).flatten(0, 1),)

    def prepare(self, inputs):
        self.digit = self.right[inputs[:, 2] - 1]
        self.adjustments = {}
        for i, v in models(inputs, self.tables).items():
            empty = torch.zeros_like(v["estimate"])
            v["twice"] = 2 * v["centered"]
            for name in ("selected", "variance"):
                group = self.groups[i][name]
                norm = lambda x: x[:, group].norm(dim=1, keepdim=True)
                scale = norm(v["estimate"]) / norm(v["additive"]).clamp_min(1.e-9)
                v["adjusted_" + name] = v["additive"] * scale
            choices = torch.stack([empty if key is None else v[key] * sign for key, sign in self.use[i]])
            self.adjustments[i] = choices.gather(0, self.mask[i][:, None].expand(-1, self.n, -1))

    def intervene_channels(self, i, args):
        z = self.group(args[0].clone())
        x = z[:self.num, :, self.s.e]
        block = x.index_select(-1, self.selected[i])
        read = self.index["read"]
        if i not in self.messages:
            self.messages[i] = block[read].float() - block[0].float()
        ids = self.gather[i][:, None].expand(-1, self.n, -1)
        data = block.gather(0, ids).float() + self.adjustments[i]
        x[:, :, self.selected[i]] = data.bfloat16()
        assert torch.equal(x[read], x[self.index["identity"]])
        assert torch.equal(x[0], x[self.index["sham"]])
        assert torch.equal(x[self.index["hold_union"]].index_select(-1, self.selected[i]), block[0])
        return (z.flatten(0, 1),)

    def tokens(self, n, b):
        s = self.s
        p = s.prefix + f"{n}{self.op}{b}="
        row = s.bos + s.encode(p)
        assert row[-2] == s.digits[b] and len(row) == s.e + 1
        assert row + [s.digits[int(a)] for a in str(n*b)] + s.nl == s.bos + s.encode(p + str(n*b) + "\n")
        return row

    def context(self, tag):
        s = self.s
        s.prefix, self.op = FORMATS[tag]
        s.r = len(s.bos + s.encode(s.prefix + "37" + self.op))
        s.e = s.r + 1
        self.tokens(37, 9)

    def trial(self, part):
        s = self.s
        self.n = len(part)
        self.prepare(torch.tensor(part, device="cuda"))
        self.messages = {}
        a = torch.tensor([self.tokens(n, b) for n, b, d in part], device="cuda")
        b = torch.tensor([self.tokens(n, d) for n, b, d in part], device="cuda")
        assert torch.all((a != b).sum(1) == 1)
        x = a.repeat(self.count, 1)
        self.group(x)[1] = b
        with hooks() as add:
            add(source(self.att), self.intervene_value)
            add(self.att.o_proj, self.intervene_heads, pre=True)
            for layer in self.sets:
                add(s.layers[layer].mlp.down_proj,
                    lambda m, args, i=layer: self.intervene_channels(i, args), pre=True)
            for step in range(4):
                z = s.m.model(x, use_cache=False).last_hidden_state
                logits = self.group(s.m.lm_head(z[:, -1].contiguous()))
                if step == 0:
                    first = logits[:self.num, :, s.digits].float()
                ids = logits.argmax(-1)
                x = self.advance(x, ids)
        out = self.group(x)[:self.num, :, s.e+1:]
        for field in (first, out):
            for k, t in (("clean", "sham"), ("read", "identity"), ("clean", "later")):
                v, w = field[self.index[k]], field[self.index[t]]
                if k == "clean" and t == "later" and field is out:
                    v, w = v[:, 0], w[:, 0]
                assert torch.equal(v, w)
        return dict(ids=out.tolist(), logits=first.tolist(),
                    channels={str(i): pack(w) for i, w in self.messages.items()})


@torch.inference_mode()
def main(key, batch, tags):
    torch.set_float32_matmul_precision("highest")
    s = Model(key)
    engine = FrozenRead(s, 54 if key == "q25" else 48)
    rows = comparison_rows()
    signature = hashlib.sha256()
    for f in ("digit_rule/transport", "digit_rule/transport_plan", "digit_rule/factors",
              "digit_rule/causal", "digit_rule/edits", "isolated/run", "isolated/merge",
              "isolated/design", "expert/plan"):
        signature.update((ROOT.parent / (f + ".py")).read_bytes())
    for tag in tags or list(FORMATS):
        if tag == "pilot":
            for fmt in FORMATS:
                engine.context(fmt)
                engine.trial(rows[:batch])
                engine.trial(rows[-1:])
                print("pilot", fmt, torch.cuda.max_memory_allocated()/2**30, flush=True)
            continue
        engine.context(tag)
        label = "transport_" + key + "_" + tag
        if (ROOT / "data" / (label + ".json.gz")).is_file():
            continue
        out = dict(meta=s.meta(), operator=engine.op, cases=rows, arms=engine.arms, bs=batch,
                   masks=engine.sets, right={i: z.tolist() for i, (_, _, z) in engine.tables.items()})
        stage = Resume(label, dict(out, code=signature.hexdigest()),
                       ["fixed_input", "fixed_plan", "repeat", "scoring", "matched"])
        out["parts"] = []
        for i in range(0, len(rows), batch):
            part = rows[i:i+batch]
            out["parts"].append(stage(i, lambda: engine.trial(part)))
            if i % (10 * batch) == 0:
                print(label, i, len(rows), time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
        write(label, out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
