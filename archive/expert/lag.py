"""Conditional effect of the previous position in the last recurrent read."""
import hashlib
import sys
import time
from contextlib import contextmanager

import numpy as np
import torch

from lag_formula import calculate
from lag_plan import arguments, bank, interventions
from plan import ROOT, PROMPTS, pairs, table, grid
from recurrent import Delta, Model, Resume, SITE, archive, backend, convolution, hooks


def scaled_energy(x):
    return x.float().flatten(1).square().sum(1)


class Lag(Delta):
    def setup(self, ix):
        self.num_rows = len(ix)
        self.ix = torch.as_tensor(ix, device="cuda")
        a, b = self.ix.T
        self.pos = torch.full((len(self.facts), len(self.facts)), -1,
                              device="cuda", dtype=torch.long)
        self.pos[a, b] = torch.arange(len(a), device="cuda")
        self.qkv = self.ref["qkv"][:, 0]
        if len(self.facts) == len(grid()):
            g = torch.as_tensor(bank(), device="cuda")
            mean = self.qkv[g].float().mean(1).bfloat16()
            nums = torch.tensor(self.facts, device="cuda")[:, 1] - 2
            self.mean = mean[nums]
            self.alternatives = {}
            idx, *samples = torch.tensor(arguments(), device="cuda").T
            for code, values in zip(("md", "pb", "mb", "pd"), samples):
                alt = torch.full_like(a, -1)
                alt[idx] = values
                self.alternatives[code] = alt
        self.prepare_index = self.before(self.ix)

    def source_vector(self, code, a, b, idx):
        if code == "d":
            return self.qkv[b]
        if code in ("mean_b", "mean_d"):
            return self.mean[a if code == "mean_b" else b]
        rows = self.alternatives[code][idx]
        assert (rows >= 0).all()
        return self.qkv[rows]

    @contextmanager
    def control(self, a, b, plan):
        # Existing response before A38 comes from the block-32 exchange or
        # the ordinary run. Never alter the hidden state or memory at R.
        att = self.att
        idx = self.pos[a, b]
        assert (idx >= 0).all()
        collecting = plan.get("collect", False)
        formula = plan.get("formula")
        which = plan.get("source")
        pos = -1
        buf = {}

        def convolve(base, module, x, args, kw):
            assert args[1] == SITE
            y = base(module, x, *args, **kw)
            assert torch.equal(x[:, :, -2], self.qkv[a])
            v = self.source_vector(which or "d", a, b, idx)
            other = x.clone()
            if "columns" in plan:
                cols = torch.as_tensor(plan["columns"], device=x.device)
                other[:, 4096:, -2].unflatten(-1, (32, 128))[:, cols] = (
                    v[:, 4096:].unflatten(-1, (32, 128))[:, cols])
            else:
                for label, lo, hi in (("q", 0, 2048), ("k", 2048, 4096), ("v", 4096, 8192)):
                    if label in plan.get("part", "qkv"):
                        other[:, lo:hi, -2] = v[:, lo:hi]
            lagged = base(module, other, *args, **kw)[:, :, -1]
            if collecting:
                buf["convolved"] = y, lagged
                buf["raw"] = x[:, :, -4:], v
            else:
                y[:, :, -1] = lagged
            return y

        def core(module, inputs):
            x, gates = inputs
            original = x.reshape(self.bs, -1, 32, 128)
            if collecting:
                buf["core"] = original[:, pos].contiguous()
                return
            if formula:
                y = original.clone()
                y[:, pos] = self.predicted[formula][idx]
                return y.view_as(x), gates
            if plan.get("check"):
                self.observed[plan["check"]].append(original[:, pos].contiguous().clone())

        def heads(m, inputs):
            z = inputs[0]
            if collecting:
                buf["pre"] = z[:, pos].clone()
            elif "keep" in plan:
                out = z.clone()
                keep = plan["keep"]
                target = out[:, pos].unflatten(-1, (32, 128))
                target[:] = self.basis["pre"][idx].unflatten(-1, (32, 128))
                target[:, keep] = z[:, pos].unflatten(-1, (32, 128))[:, keep]
                return (out,)

        def scalar(label):
            def cache(m, args, y):
                buf[label] = y
            return cache

        with hooks() as add:
            if collecting:
                add(att.in_proj_a, scalar("decay"))
                add(att.in_proj_b, scalar("write"))
            if collecting or formula or plan.get("check"):
                add(att.norm, core, pre=True)
            if collecting or "keep" in plan:
                add(att.out_proj, heads, pre=True)
            if collecting or which:
                with convolution(convolve):
                    yield
            else:
                yield
        if collecting:
            vectors, errors = calculate(att, buf, backend)
            for label, data in (("predicted", vectors), ("errors", errors),
                                ("basis", {k: buf[k] for k in ("pre", "core")})):
                for k, v in data.items():
                    getattr(self, label).setdefault(k, []).append(v)

    def form(self):
        """Capture the unedited convolution and the counterfactual before the final projection."""
        self.predicted, self.errors, self.basis = {}, {}, {}
        expected = {"control": {}, "lag": dict(source="d", check="lag"),
                    "value": dict(source="d", part="v", check="value")}
        check = {}
        self.observed = {"lag": [], "value": []}
        for name, plan in expected.items():
            plan = plan or {"collect": True}
            tokens = []
            scores = []
            chunk = self.bs * self.window
            for j in range(0, len(self.ix), chunk):
                t, x = self.forward(self.ix[j:j+chunk], self.prepare_index[j:j+chunk], plan)
                tokens.extend(t)
                scores.extend(x)
                print(name, j, time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
            check[name] = (tokens, scores)
        for data in (self.predicted, self.errors, self.basis, self.observed):
            for k, v in data.items():
                data[k] = torch.cat(v)[:len(self.ix)]
        for name, observed in self.observed.items():
            actual = observed.float() - self.basis["core"].float()
            self.errors[name+"_changed"] = scaled_energy(actual)
            part = "total" if name == "lag" else "value"
            for mode in ("native", "explicit"):
                key = mode+"_"+part
                self.errors[key+"_error"] = scaled_energy(self.predicted[key].float()-observed.float())
        return check

    def evaluate(self, ids, plans, stage):
        result = dict(ids={}, scores={})
        index = self.ix[ids]
        after = self.prepare_index[ids]
        for name, plan in plans.items():
            tokens, scores = [], []
            chunk = self.bs * self.window
            for j in range(0, len(index), chunk):
                t, y = stage(name + str(j), lambda: self.forward(index[j:j+chunk], after[j:j+chunk], plan))
                tokens.extend(t)
                scores.extend(y)
            result["ids"][name] = tokens
            result["scores"][name] = scores
            print(name, time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
        return result


@torch.inference_mode()
def main(bs, window, tag):
    import tower
    torch.set_float32_matmul_precision("highest")
    pilot = tag == "pilot"
    mode = "original" if pilot else tag
    key = "lag_" + tag
    reference = table("delta_" + mode)
    s = Model("q4")
    index = pairs()
    if pilot:
        mini = grid()[:2*bs]
        tower.grid = lambda: mini
        which = np.flatnonzero(index.max(1) < len(mini))[:bs]
        assert len(which) > 0
    else:
        which = np.arange(len(index))
    engine = Lag(s, bs, PROMPTS[mode], window)
    if not pilot:
        assert engine.obs == table(mode)["obs"]
    assert s.meta() == reference["meta"]
    engine.setup(index[which])
    comparisons = engine.form()
    normal, matched = interventions(reference["rank"]["order"])
    if pilot:
        normal = {k: v for k, v in normal.items() if "mean" not in k}
    header = dict(meta=s.meta(), index=index[which].tolist(), bs=bs, window=window,
                  interventions=normal, crossed=matched, source=mode, matches=arguments())
    h = hashlib.sha256()
    for item in ("tower", "recurrent", "rec_plan", "lag", "lag_formula", "lag_plan", "plan", "run"):
        h.update((ROOT / (item+".py")).read_bytes())

    def run(stage, ix, plans):
        cached = Resume(key+"_"+stage, dict(header, code=h.hexdigest()),
                         ["consensus", "repeat", "matched"])
        return engine.evaluate(ix, plans, cached)

    data = run("comparison", slice(None), normal)
    for i, k in enumerate(("ids", "scores")):
        for arm in ("same", "full", "native_lag", "swap_lag"):
            assert np.array_equal(data[k][arm], np.array(reference["test"][k][arm])[which]), (k, arm)
        for a, b in [("control", "full"), ("lag", "swap_lag"), ("value", "v")]:
            assert comparisons[a][i] == data[k][b]
    errors = {k: y.tolist() for k, y in engine.errors.items()}
    for code in ("native", "explicit"):
        for term, origin in (("total", "lag"), ("value", "value")):
            rms = (sum(errors[code+"_"+term+"_error"])/sum(errors[origin+"_changed"]))**.5
            print(code, term, "relative rms", rms, flush=True)
    if pilot:
        print("pilot passed", flush=True)
        return
    ix = np.asarray(arguments())[:, 0]
    crossed = run("sources", ix, matched)
    for k in ("ids", "scores"):
        for a, b in [("full", "full"), ("same", "same"), ("lag", "swap_lag")]:
            assert np.array_equal(crossed[k][a], np.array(data[k][b])[ix])
    archive(key, dict(header, errors=errors, comparison=data, sources=crossed))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
