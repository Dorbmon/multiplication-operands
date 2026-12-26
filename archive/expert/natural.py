"""Actual Qwen4 donors and downstream dependence on M38 and the final mixer."""
import hashlib
import sys
import time

import numpy as np
import torch

from joint_plan import means
from mixed import Factorial
from mixed_plan import assignments
from natural_plan import ANCHORS, STATES, FACTORS, OBSERVED, PANELS, inputs
from plan import ROOT, PROMPTS, pairs, table, unpack
from recurrent import Model, Resume, archive, hooks


class Followup(Factorial):
    def sources(self, panel, rows, pilot):
        self.panel = panel
        if panel == "means":
            self.prepare_rows(rows, pilot)
        else:
            self.live = None
            self.index = torch.as_tensor(rows, device="cuda")
            self.qkv = self.ref["qkv"][:, 0]
            self.states = self.before(self.index)

    def conditions(self, c, digits):
        if self.panel == "means":
            return super().conditions(c, digits)
        a, b = self.index[c].T
        return a, self.qkv[b, 4096:], self.ref["history"][a, -1], self.states[c]

    def expected_result(self, expected, field, name, g, column):
        if self.panel == "means":
            return super().expected_result(expected, field, name, g, column)
        return np.asarray(expected[field][OBSERVED[name]])[column]

    def diagnostic(self, midpoint, end, store, actual, count, history):
        # Group-wise normalization and sigmoid feeding the *real* final
        # unembedding. Keep all bfloat16 operations in their original order.
        mixer = self.s.m.model.hyper_connection_mixer
        hc = mixer.hc_count
        norm = mixer.hc_norm
        assert hc == 4 and mixer.block_inject_weight is None and norm.group_size == mixer.hidden_size
        weight = (1+norm.weight.float()).view(hc, mixer.hidden_size)
        size = (hc, mixer.hidden_size)
        factors = {}
        buffer = {}

        def take(name, hidden):
            win, logits = self.score(hidden[:, None])
            result = buffer.setdefault(name, dict(ids=[], scores=[]))
            result["ids"].append(win)
            result["scores"].append(logits)

        def observe(name, state, first):
            gate = []
            # Calling the full mixer preserves matrix shapes on all prompts.
            with hooks() as add:
                add(mixer.input_mix_weight_up, lambda m, a, h: gate.append(h[:, -1].clone()))
                first[:, -1] = state
                y = mixer(first)[:, -1]
            assert len(gate) == 1
            raw = state.float().unflatten(-1, size)
            scale = torch.rsqrt(raw.square().mean(-1, keepdim=True)+norm.eps)
            w = gate[0].sigmoid().unflatten(-1, size)
            check = ((raw*scale*weight).bfloat16()*w).mean(-2)
            assert torch.equal(y, check)
            factors[name] = raw, scale, w

        # Immediate effect of reinserting the actually rounded change at M38.
        # Decompose total effect into three writes with bit-identical endpoints.
        i = midpoint["both"].float()-midpoint["drop_m38"].float()
        d = store["both"]["a39"].float()-actual["a39"].float()
        e = end["both"].float()-end["drop_m38"].float()
        delta = [i, d-i, e-d]
        for start in range(0, len(history), self.bs):
            use = slice(start, start+self.bs)
            first = history[use].clone()
            for key in STATES:
                observe(key, end[key][use], first)
            for anchor in ANCHORS:
                _, base_scale, base_gate = factors[anchor]
                for key, (raw, scale, gate) in factors.items():
                    for m, label in enumerate(FACTORS):
                        gain = scale if m & 1 else base_scale
                        coef = gate if m & 2 else base_gate
                        h = ((raw*gain*weight).bfloat16()*coef).mean(-2)
                        take("_".join([anchor, key, label]), h)
            for m in range(8):
                last = end["drop_m38"][use].float()
                for j, value in enumerate(delta):
                    if m & (1 << j):
                        last = last+value[use]
                first[:, -1] = last.bfloat16()
                if m in (0, 7):
                    assert torch.equal(first[:, -1], end["both" if m else "drop_m38"][use])
                take("restore"+str(m), mixer(first)[:, -1])
        return {"probe": {k: {field: torch.cat(q)[:count].tolist() for field, q in result.items()}
                          for k, result in buffer.items()}}


@torch.inference_mode()
def main(bs, window, mode):
    torch.set_float32_matmul_precision("highest")
    pilot = mode == "pilot"
    tag = "original" if pilot else mode
    assert tag in PROMPTS and bs == 80
    src = table("disentangle_"+tag)
    s = Model("q4")
    model = Followup(s, bs, PROMPTS[tag], window)
    assert s.meta() == src["meta"] and model.obs == table(tag)["obs"]
    assert np.array_equal(model.ref["qkv"][:, 0, 4096:].float().cpu().numpy(), unpack(src["values"], 4096))
    signature = hashlib.sha256()
    for name in ("natural", "natural_plan", "mixed", "mixed_plan", "run", "joint", "joint_plan",
                 "recurrent", "tower", "lag", "plan", "disentangle_plan"):
        signature.update((ROOT/(name+".py")).read_bytes())
    for t in means():
        signature.update(t.tobytes())
    for panel in PANELS:
        ref, _, g = inputs(panel)
        if panel == "means":
            rows, c, _, _, _ = assignments()
            expected = table("joint_"+tag)["results"]
            if pilot:
                keep = (g <= 3) & (c < bs)
                c, g = c[keep], g[keep]
                rows = rows[:bs]
                ref = ref[keep]
            assert np.array_equal(rows[c], ref)
        else:
            rows = pairs()
            assert src["index"][:len(rows)] == rows.tolist()
            expected = src["results"]
            if pilot:
                rows, g, ref = rows[:bs+4], g[:bs+4], ref[:bs+4]
            c = np.arange(len(rows))
            assert np.array_equal(rows[:, 0], ref)
        model.sources(panel, rows, pilot)
        key = "natural_"+panel+"_"+mode
        header = dict(meta=s.meta(), bs=bs, window=window, tag=tag, panel=panel, index=ref.tolist(),
                      targets=g.tolist())
        stage = Resume(key, dict(header, signature=signature.hexdigest()), ["consensus", "repeat", "matched"])
        groups = []
        for j in range(0, len(g), bs*window):
            ix = slice(j, j+bs*window)
            batch = stage(str(j), lambda: model.assignment(c[ix], g[ix], expected))
            groups.append(batch)
            print(panel, j, len(g), time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
        if pilot:
            print("pilot passed", panel)
        else:
            archive(key, dict(header, groups=groups))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
