"""Cross two independent eight-level changes with unchanged controls."""
import hashlib
import sys
import time

import numpy as np
import torch

from joint_plan import DIGITS, design, means
from lag import Lag
from plan import ROOT, PROMPTS, grid, table, unpack
from recurrent import Model, Resume, archive


class Assigned(Lag):
    def source_vector(self, code, a, b, indices):
        # Only V before convolution. Never substitute a real alternative prompt.
        assert code in DIGITS
        z = self.qkv[a].clone()
        z[:, 4096:] = self.lag_means[code-1]
        return z

    def prepare(self, levels, rows):
        self.qkv = self.ref["qkv"][:, 0]
        e, v = means()
        expert = torch.tensor(e, device="cuda", dtype=torch.bfloat16)
        self.lag_means = torch.tensor(v, device="cuda", dtype=torch.bfloat16)
        n = len(grid())
        a = torch.tensor(rows, device="cuda")
        changed = torch.tensor(levels, device="cuda")[:, None].expand(-1, len(a))
        # The parent method reads the second index only from the expert table.
        # Extend it by eight synthetic entries, leaving the real entries intact.
        z = self.b["z"]
        assert z.shape == (n, 512)
        self.b["z"] = torch.cat([z, expert], 0)
        a = a.expand_as(changed)
        idx = torch.stack([a, torch.where(changed == 0, a, n+changed-1)], dim=-1)
        self.pos = torch.full((n, n+len(DIGITS)), -1, dtype=torch.long, device="cuda")
        self.pos[idx[..., 0], idx[..., 1]] = 0
        states = self.before(idx.flatten(0, 1)).view(len(levels), len(rows), -1)
        self.b["z"] = z
        assert torch.equal(states[0], self.ref["history"][a[0], -1])
        return idx, states

    def trials(self, levels, rows, stage):
        idx, states = self.prepare(levels, rows)
        result = dict(ids=[], scores=[])
        for i, z in enumerate(levels):
            tokens, logits = [], []
            for q in levels:
                plan = dict(source=q, part="v") if q else {}
                y, ls = stage(f"{z}_{q}", lambda: self.forward(idx[i], states[i], plan))
                tokens.append(y)
                logits.append(ls)
            result["ids"].append(tokens)
            result["scores"].append(logits)
            print("expert", z, len(rows), time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
        for k, old in (("ids", "native"), ("scores", "digits")):
            assert np.array_equal(result[k][0][0], np.array(self.obs[old])[rows])
        return result


@torch.inference_mode()
def main(bs, window, tag):
    torch.set_float32_matmul_precision("highest")
    pilot = tag == "pilot"
    mode = "original" if pilot else tag
    key = "joint_"+tag
    assert tag in ("pilot", *PROMPTS)
    rows, dev, count = design()
    levels = [0, *DIGITS]
    if pilot:
        rows, levels = rows[:bs], [0, 2, 7]
    assert len(rows) <= bs*window
    s = Model("q4")
    engine = Assigned(s, bs, PROMPTS[mode], window)
    old = table(mode)
    assert engine.obs == old["obs"] and s.meta() == old["meta"]
    v = engine.ref["qkv"][:, 0, 4096:].float().cpu().numpy()
    assert np.array_equal(v, unpack(table("disentangle_"+mode)["values"], 4096))
    header = dict(meta=s.meta(), source=mode, bs=bs, window=window, levels=levels,
                  index=rows.tolist(), dev=dev.tolist(), support=count.tolist())
    sig = hashlib.sha256()
    for file in ("plan", "run", "lag", "recurrent", "rec_plan", "tower", "lag_formula",
                 "disentangle_plan", "joint_plan", "joint"):
        sig.update((ROOT/(file+".py")).read_bytes())
    for t in means():
        sig.update(t.tobytes())
    stage = Resume(key, dict(header, code=sig.hexdigest()), ["consensus", "repeat", "matched"])
    data = engine.trials(levels, rows, stage)
    if pilot:
        print("pilot passed", flush=True)
        return
    archive(key, dict(header, results=data))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
