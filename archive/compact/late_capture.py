"""Extract a label-free channel ranking and contract the later MLP weights."""
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from capture import (ALL, BACKGROUNDS, DATA, PROMPTS, SITES, Merges, Model, contractions,
                     coordinates, explicit, inputs, lookups, name, norm_parameters,
                     save, select, set_prefix)
from plan_compact import TRAIN, read
from program import load
from late import Extended
from late_plan import PRIMARY, select_channels

FP = torch.float64


def transform(t, i, idx=None):
    block = t.model.layers[i]
    scale, eps = norm_parameters(t.model, block.post_attention_layernorm)
    choose = slice(None) if idx is None else idx
    g, u = (m.weight[choose].double()*scale for m in (block.mlp.gate_proj, block.mlp.up_proj))
    return g, u, block.mlp.down_proj.weight[:, choose].double(), eps


def pass_one(t, bank, i, delta):
    """Track the normalized linear maps, outputs and actual activation change."""
    g, u, w, eps = transform(t, i)
    ref = bank[i]["x"][:1].double()
    y = torch.cat([ref, ref+delta])
    scale = (y.square().mean(1, keepdim=True) + eps).rsqrt()
    h, v = ((y*scale)@p.T for p in (g, u))
    act = F.silu(h)*v
    change = act[1:]-act[0]
    return delta + change@w.T, (y[1:], scale[1:], h[1:], v[1:], change)


def pullback(t, bank, start, d, rank):
    """Reverse-mode derivatives of all ten scores, including RMSNorm and residuals."""
    layers = list(range(t.merge+1, 24))
    cache = {}
    z = start
    for i in layers:
        z, cache[i] = pass_one(t, bank, i, z)
    sensitivity = {}
    jac = d.unsqueeze(0).expand(len(z), -1, -1)
    for i in reversed(layers):
        y, scale, h, v, change = cache.pop(i)
        g, u, w, eps = transform(t, i)
        aj = jac @ w
        if rank:
            assert len(start) == 270
            sensitivity[str(i)] = dict(
                sensitivity=(aj.square().sum(1)*change.square()).sum(0).tolist(),
                direct=((d@w).square().sum(0)*change.square().sum(0)).tolist(),
                variance=change.var(dim=0, correction=0).tolist())
        sigma = torch.sigmoid(h)
        gu = v*sigma*(1+h*(1-sigma))
        gz = (aj*gu[:, None])@g + (aj*F.silu(h)[:, None])@u
        # d(y/r) = (I - yy'/(d r^2))/r
        jac = jac + scale[:, None]*(gz - (gz*y[:, None]).mean(-1, keepdim=True)
                                     *y[:, None]*scale.square()[:, None])
        del g, u, w, gz, aj
    # Independently check an input direction for every row by central differences.
    rng = torch.Generator(device=start.device).manual_seed(52709)
    direction = torch.randn(start.shape, device=start.device, generator=rng, dtype=FP)
    direction = F.normalize(direction, dim=1)
    h = 1.e-5
    mask = {i: None for i in layers}
    a = explicit(t, bank, start+h*direction, mask, FP)[0]
    b = explicit(t, bank, start-h*direction, mask, FP)[0]
    fd = ((a-b)@d.T)/(2*h)
    predicted = (jac@direction.unsqueeze(-1)).squeeze(-1)
    rel = float((fd-predicted).norm()/predicted.norm())
    print("Jacobian residual", rel, flush=True)
    assert rel < 1.e-5
    return jac, sensitivity, rel


def project(t, bank, lower, a, d, upper, jac):
    """Store the upper contractions on the augmented coordinate space."""
    col = [a]
    for i, idx in upper.items():
        if idx:
            col.append(t.model.layers[i].mlp.down_proj.weight[:, idx].double())
    A = torch.cat(col, 1)
    dim, total = A.shape
    assert total == 236+PRIMARY
    result = dict(lower)
    def put(label, x):
        result["upper_"+label] = x.cpu().numpy()
    result.update(upper_channels=coordinates(upper), upper_offset=lower["offset"])
    put("gram", A.T@A/dim)
    put("digit", d@A)
    put("fold", jac@a)
    for i, idx in upper.items():
        if not idx:
            continue
        g, v, w, eps = transform(t, i, idx)
        x = bank[i]["x"][0].double()
        rows = torch.stack([g, v])
        k = str(i)
        put("den"+k, x.square().mean()+eps)
        put("cross"+k, x@A/dim)
        put("base"+k, rows@x)
        put("connections"+k, rows.flatten(0, 1)@A)
    return result


def calculate(t, mask, label, ranked, pilot):
    t.nums, t.mult = torch.tensor(ALL, device="cuda").T
    bank = t.trace(t.tables()["mean"])
    s = t.model
    gain, _ = norm_parameters(s, s.m.model.norm)
    d = s.m.lm_head.weight[s.digits].double()*gain
    d = d-d.mean(0)
    a, lower = contractions(t, bank, mask, inputs(t), d)
    baseline = load(DATA/(label+".npz"))
    assert all(np.array_equal(x, baseline.a[k]) for k, x in lower.items())
    coords = baseline.run(*np.array(ALL).T)[1]
    delta = torch.as_tensor(coords, device="cuda") @ a.T
    idx = np.flatnonzero(TRAIN[np.asarray(ALL)[:, 0]-10])
    if ranked is None:
        assert label == name(s.key, "original", "small")
        _, scores, err = pullback(t, bank, delta[idx], d, True)
        ranked = dict(scores=scores, dev=idx.tolist(), relative_error=err)
    plans = select_channels(t.merge, ranked["scores"])
    primary = str(PRIMARY)
    jac, _, error = pullback(t, bank, delta[:1]*0, d, False)
    arrays = project(t, bank, lower, a, d, plans[primary], jac[0])
    circuit = Extended(arrays)
    scores, upper_delta = circuit.run(*np.array(ALL).T)
    computed_fold, _ = circuit.run(*np.array(ALL).T, fold=True)
    final = bank[t.merge]["last"][0].double()
    expected = final @ d.T + delta @ jac[0].T
    check = dict(fold=float(np.max(abs(computed_fold-expected.cpu().numpy()))))
    trials = {}
    for key, m in plans.items():
        if pilot and key not in (primary, "all", "8", "without"):
            continue
        z, activations = explicit(t, bank, delta, m, FP)
        y = ((z+final)@d.T).cpu().numpy()
        if key == primary:
            check.update(scores=float(np.max(abs(scores-y))),
                         channels=float(np.max(abs(upper_delta-activations.cpu().numpy()))))
            assert np.array_equal(scores.argmax(1), y.argmax(1))
        trials[key] = y.tolist()
    print(label, "maximum errors", check, "peak", torch.cuda.max_memory_allocated()/2**30,
          time.ctime(), flush=True)
    assert max(check.values()) < 1.e-7
    report = dict(label=label, errors=check, tangent_error=error, settings=trials,
                  selected=plans[primary], cases=ALL)
    if label == name(s.key, "original", "small"):
        report["ranking"] = ranked
    return arrays, report, ranked


@torch.inference_mode()
def main(key, bs, tags):
    torch.set_float32_matmul_precision("highest")
    s = Model(key)
    mask = select(key)["128"]
    first = "late_"+name(key, "original", "small")
    ranking = None
    for prompt in tags or PROMPTS:
        pilot = prompt == "pilot"
        fmt = "original" if pilot else prompt
        set_prefix(s, PROMPTS[fmt])
        lookup = lookups(s, 90)
        for bg, ref in BACKGROUNDS.items():
            label = name(key, fmt, bg)
            tag = "late_"+label
            if (DATA/(tag+".json.gz")).exists() and not pilot:
                continue
            if ranking is None and tag != first:
                ranking = read(first)["ranking"]
            t = Merges(s, ref, bs, lookup)
            arrays, obj, ranking = calculate(t, mask, label, ranking, pilot)
            obj.update(meta=s.meta(), bs=bs, site=SITES[key], reference=ref)
            if pilot:
                print("pilot passed", flush=True)
                return
            save(tag, arrays, obj)
            del t


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
