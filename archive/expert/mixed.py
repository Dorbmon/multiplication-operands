"""Decompose and intervene on the joint response to the two assigned digit means."""
import hashlib
import sys
import time

import numpy as np
import torch

from joint import Assigned
from joint_plan import DIGITS, means
from mixed_plan import BRANCHES, SITES, INNER, SUBSETS, CUTS, assignments
from plan import ROOT, PROMPTS, table
from recurrent import Model, Resume, archive, convolution, hooks


def subtractive(data, name):
    return data["x"][name].float()+data["v"][name].float()-data["old"][name].float()


class Factorial(Assigned):
    def prepare_rows(self, rows, pilot=False):
        levels = list(range(9)) if not pilot else [0, 1, 2, 3]
        _, self.states = self.prepare(levels, rows)
        self.indices = torch.as_tensor(rows, device="cuda")
        self.live = None

    def block(self, layer, x, j):
        call = layer.forward if self.live == j else layer
        self.live = j
        return call(x, **self.kw[j])

    def conditions(self, c, digits):
        return self.indices[c], self.lag_means[digits-1], self.states[0, c], self.states[digits, c]

    def expected_result(self, expected, field, name, g, column):
        a, b = BRANCHES[name]
        return np.asarray(expected[field])[g*a, g*b, column]

    def diagnostic(self, midpoint, end, store, actual, count, history):
        return {}

    def assignment(self, column, g, expected):
        """All assignments in one group have the same layout, including the padding."""
        count = len(column)
        c = self.pad(torch.as_tensor(column, device="cuda"))
        digits = self.pad(torch.as_tensor(g, device="cuda"))
        ids, vbank, same, change = self.conditions(c, digits)
        pre = self.ref["history"][ids]
        n = len(ids)
        store = {}
        midpoint = {}
        original39 = {}
        end = {}
        deltas = {}
        assert torch.equal(same, pre[:, -1])

        def advance(j, previous, last, value, record=None, replace=None, keep_history=False):
            """Replace only the equals entry inside a single block."""
            level = self.s.layers[j]
            outputs, prefix = [], []
            cache = {}
            for i in range(0, n, self.bs):
                ix = slice(i, i+self.bs)
                x = previous[ix].clone()
                x[:, -1] = last[ix]

                def locality(label, state):
                    mat = state.reshape(self.bs, -1, state.numel()//self.bs//x.shape[1])
                    if record is not None:
                        cache.setdefault(label, []).append(mat[:, -1].clone())
                    if replace and label in replace:
                        edited = mat.clone()
                        edited[:, -1] = replace[label][ix].to(edited.dtype)
                        return edited.reshape_as(state)
                    return state

                def conv(base, m, raw, args, kw):
                    assert args[1] == 38
                    v = base(m, raw, *args, **kw)
                    assert torch.equal(raw[:, :, -2], self.qkv[ids[ix]])
                    if value:
                        lag = raw.clone()
                        lag[:, 4096:, -2] = vbank[ix]
                        alt = base(m, lag, *args, **kw)
                        # Restore every other position, including R itself.
                        assert torch.equal(alt[:, :4096, -1], v[:, :4096, -1])
                        v[:, 4096:, -1] = alt[:, 4096:, -1]
                    if record is not None:
                        cache.setdefault("convolution", []).append(v[:, 4096:, -1].clone())
                    if replace and "convolution" in replace:
                        v[:, 4096:, -1] = replace["convolution"][ix].to(v.dtype)
                    return v

                def before_norm(m, args):
                    return locality("core", args[0]), args[1]

                def before_gate_output(m, args):
                    return (locality("gated", args[0]),)

                def pre_mlp(m, args):
                    return (locality("a"+str(j), args[0]),)

                with hooks() as add:
                    add(level.mlp_hyper_connection, pre_mlp, pre=True)
                    if j == 38:
                        add(level.linear_attn.norm, before_norm, pre=True)
                        add(level.linear_attn.out_proj, before_gate_output, pre=True)
                        with convolution(conv):
                            h = self.block(level, x, j)
                    else:
                        h = self.block(level, x, j)
                outputs.append(h[:, -1].clone())
                if keep_history:
                    prefix.append(h.clone())
                else:
                    assert torch.equal(h[:, :-1], original39[j][ix, :-1])
            combined = torch.cat(outputs)
            if keep_history:
                original39[j] = torch.cat(prefix)
            if record is not None:
                record.update({k: torch.cat(v) for k, v in cache.items()})
                record["m"+str(j)] = combined
            return combined

        # Complete all work in B38 before loading B39.
        for name, (a, b) in BRANCHES.items():
            store[name] = {}
            midpoint[name] = advance(38, pre, change if a else same, b, store[name], keep_history=name == "old")
        past = torch.zeros_like(same, dtype=torch.float32)
        for name in (*INNER, "a38"):
            midpoint[name] = advance(38, pre, change, True, replace={name: subtractive(store, name)})
        for name in SITES[:2]:
            interaction = store["both"][name].float()-subtractive(store, name)
            deltas[name] = interaction-past
            past = interaction
        midpoint["drop_a38"] = midpoint["a38"]
        midpoint["m38"] = subtractive(store, "m38").bfloat16()
        midpoint["drop_m38"] = (midpoint["both"].float()-deltas["m38"]).bfloat16()
        # Earlier positions of all rows are equal. Keep the exact natural cache.
        # Record A39 on this additional branch for the response test.
        removed = {}
        for name, h in midpoint.items():
            if name == "drop_a38":
                end[name] = end["a38"]
            else:
                record = removed if name == "drop_m38" else store.get(name)
                end[name] = advance(39, original39[38], h, False, record, keep_history=name == "old")
        for name in SITES[2:]:
            interaction = store["both"][name].float()-subtractive(store, name)
            deltas[name] = interaction-past
            past = interaction
        before = subtractive(store, "a39")
        end["a39"] = advance(39, original39[38], midpoint["both"], False, replace={"a39": before})
        local = store["both"]["a39"].float()-deltas["a39"]
        end["drop_a39"] = advance(39, original39[38], midpoint["both"], False, replace={"a39": local})
        end["drop_m39"] = (end["both"].float()-deltas["m39"]).bfloat16()
        additive = subtractive(store, "m39")
        end["m39"] = additive.bfloat16()
        assert set(end) == set(BRANCHES) | set(CUTS)
        maxerr = ((sum(deltas.values())+additive)-end["both"].float()).abs().max().item()
        assert maxerr < 1.e-4
        for mask, name in enumerate(SUBSETS):
            x = additive.clone()
            for j, layer in enumerate(SITES):
                if mask & (1 << j):
                    x = x+deltas[layer]
            end[name] = x.bfloat16()
        assert torch.equal(end[SUBSETS[0]], end["m39"])
        assert torch.equal(end[SUBSETS[-1]], end["both"])

        predictions = {}
        for name, last in end.items():
            parts = []
            for i in range(0, n, self.bs):
                ix = slice(i, i+self.bs)
                x = original39[39][ix].clone()
                x[:, -1] = last[ix]
                parts.append(self.score(self.s.m.model.hyper_connection_mixer(x)))
            ids1, scores = [torch.cat(v)[:count] for v in zip(*parts)]
            predictions[name] = dict(ids=ids1.tolist(), scores=scores.tolist())
            if name in BRANCHES:
                for field, output in predictions[name].items():
                    want = self.expected_result(expected, field, name, g, column)
                    assert np.array_equal(output, want), (name, field, np.max(np.abs(want-output)))
        sizes = dict((k, v.norm(dim=-1)[:count].tolist()) for k, v in deltas.items())
        checks = self.diagnostic(midpoint, end, store, removed, count, original39[39])
        return dict(predictions=predictions, norms=sizes, error=maxerr, **checks)


@torch.inference_mode()
def main(bs, window, tag):
    torch.set_float32_matmul_precision("highest")
    pilot = tag == "pilot"
    mode = "original" if pilot else tag
    assert mode in PROMPTS and bs == 80
    panel = table("joint_"+mode)
    model = Model("q4")
    path = Factorial(model, bs, PROMPTS[mode], window)
    assert model.meta() == panel["meta"] and path.obs == table(mode)["obs"]
    rows, column, f, g, never = assignments()
    assert panel["index"] == rows.tolist()
    if pilot:
        places = np.flatnonzero((g <= 3) & (column < bs))
        column, g = column[places], g[places]
        rows = rows[:bs]
        assert len(column) > bs and len(np.unique(g)) > 1
    path.prepare_rows(rows, pilot)
    header = dict(meta=model.meta(), bs=bs, window=window, tag=mode, inputs=rows.tolist(),
                  columns=column.tolist(), targets=g.tolist())
    sig = hashlib.sha256()
    for name in ("mixed", "mixed_plan", "run", "joint", "joint_plan", "recurrent", "tower",
                 "lag", "plan", "disentangle_plan"):
        sig.update((ROOT/(name+".py")).read_bytes())
    for t in means():
        sig.update(t.tobytes())
    stage = Resume("mixed_"+tag, dict(header, signature=sig.hexdigest()), ["consensus", "repeat", "matched"])
    groups = []
    group = bs*window
    for j in range(0, len(g), group):
        idx = slice(j, j+group)
        results = stage(str(j), lambda: path.assignment(column[idx], g[idx], panel["results"]))
        groups.append(results)
        print("rows", j, len(g), time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
    if pilot:
        print("pilot passed", flush=True)
    else:
        archive("mixed_"+tag, dict(header, groups=groups))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
