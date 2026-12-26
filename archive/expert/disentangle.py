"""Separate source digit from multiplier before the A38 value convolution."""
import hashlib
import sys

import numpy as np
import torch

from disentangle_plan import FACTORS, combined, development, maps, matched, source_plans, test_plans
from lag import Lag
from plan import PROMPTS, ROOT, grid, pack, pairs, table, unpack
from recurrent import Model, Resume, archive


class Cross(Lag):
    def configure(self, index, pos, examples):
        self.ix = torch.as_tensor(index, device="cuda")
        self.pos = torch.full((len(self.facts), len(self.facts)), -1, device="cuda", dtype=torch.long)
        a, b = self.ix.T
        self.pos[a, b] = torch.arange(len(a), device="cuda")
        assert torch.equal(self.pos[a, b], torch.arange(len(a), device="cuda"))
        self.qkv = self.ref["qkv"][:, 0]
        assert self.qkv.dtype == torch.bfloat16 and self.qkv.size(1) == 8192
        self.alternatives = {}
        for src, col in zip(FACTORS, matched()[:, 2:].T):
            loc = self.alternatives[src] = torch.full_like(a, -1)
            loc[pos] = torch.tensor(col, device="cuda")
        # Fixed development directions and coefficient differences.
        q, c = maps(examples)
        self.q = {k: torch.tensor(v, device="cuda", dtype=torch.float64) for k, v in q.items()}
        nums, mul = torch.tensor(grid(), device="cuda").T
        self.coef = {k: torch.tensor(v, device="cuda", dtype=torch.float64)[ix]
                     for (k, v), ix in zip(c.items(), (mul-2, nums*mul//100-1))}
        self.prepare_index = self.before(self.ix)
        self.edited = {}
        for src, col in self.alternatives.items():
            alt = torch.stack([a[pos], col[pos]], dim=1)
            self.edited[src] = self.before(alt)

    def source_vector(self, code, a, b, idx):
        if code in (*FACTORS, "d"):
            return super().source_vector(code, a, b, idx)
        mode, space = code.split("_", 1)
        ref = self.qkv[a].clone()
        value = ref[:, 4096:].double()
        change = self.qkv[b, 4096:].double()-value
        if space.startswith("coef_"):
            coeff = self.coef[space[-1]]
            x = coeff[b]-coeff[a]
        else:
            q = self.q[space]
            x = (change@q)@q.T
        if mode == "size":
            norm = x.norm(dim=1, keepdim=True)
            assert (norm > 1.e-12).all()
            x *= change.norm(dim=1, keepdim=True)/norm
        elif mode == "omit":
            x = change-x
        else:
            assert mode in ("give", "base")
        ref[:, 4096:] = (value+x).bfloat16()
        return ref

    def separate(self, pos, plans, stage):
        saved = self.prepare_index
        results = dict(ids={}, scores={})
        for label, settings in plans.items():
            if "expert" in settings:
                z = self.prepare_index = saved.clone()
                z[pos] = self.edited[settings["expert"]]
            else:
                self.prepare_index = saved
            out = self.evaluate(pos, {label: settings}, stage)
            for k in results:
                results[k].update(out[k])
        self.prepare_index = saved
        return results


@torch.inference_mode()
def main(bs, window, tag):
    torch.set_float32_matmul_precision("highest")
    pilot = tag == "pilot"
    mode = "original" if pilot else tag
    key = "disentangle_"+mode
    ref = table("lag_"+mode)
    control = table("delta_original")
    head = control["rank"]["order"][0]
    s = Model("q4")
    index, pos = combined()
    engine = Cross(s, bs, PROMPTS[mode], window)
    assert engine.obs == table(mode)["obs"] and s.meta() == ref["meta"]
    x = engine.ref["qkv"][:, 0, 4096:].float().cpu().numpy()
    fit = x if mode == "original" else unpack(table("disentangle_original")["values"], 4096)
    engine.configure(index, pos, fit[development()])
    normal, crossed = test_plans(), source_plans(head)
    header = dict(meta=s.meta(), source=mode, bs=bs, window=window, index=index.tolist(),
                  pos=pos.tolist(), matches=matched().tolist(), interventions=normal, donors=crossed)
    sig = hashlib.sha256()
    for file in ("plan", "run", "lag", "lag_plan", "recurrent", "rec_plan", "tower", "lag_formula",
                 "disentangle", "disentangle_plan"):
        sig.update((ROOT/(file+".py")).read_bytes())
    sig.update(fit.tobytes())
    def cache(key):
        return Resume(key, dict(header, code=sig.hexdigest()), ["consensus", "repeat", "matched"])
    if pilot:
        normal = {k: v for k, v in normal.items() if k in ("same", "full", "value", "base_value",
                                                 "size_coef_h", "omit_pure_b", "give_h")}
        crossed = {k: v for k, v in crossed.items() if k in ("same", "full", "value", "base_value",
                                               "gb", "one_fd", "expert_gb", "both_fb")}
    data = engine.evaluate(slice(None), normal, cache(key+"_planes"))
    donors = engine.separate(pos, crossed, cache(key+"_donors"))
    n = len(pairs())
    assert np.array_equal(index[:n], pairs())
    for field in ("ids", "scores"):
        for src, prev in (("same", "same"), ("full", "full"), ("value", "v")):
            assert data[field][src][:n] == ref["comparison"][field][prev]
        for src in ("same", "full", "value", "base_value"):
            assert np.array_equal(donors[field][src], np.asarray(data[field][src])[pos])
    if pilot:
        print("pilot passed", flush=True)
        return
    archive(key, dict(header, values=pack(x), results=data, crossed=donors))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
