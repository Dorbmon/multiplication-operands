"""Extract contractions of actual checkpoint weights and validate the reduced program."""
import base64
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from plan_compact import (BACKGROUNDS, DATA, PROMPTS, ROOT, SITES, coordinates, name, save, select)
from program import Circuit
sys.path.insert(0, str(ROOT.parent / "isolated"))
from merge import Merges
from design import ALL, variants
from runtime import Model
from fixed_input import lookups
from interchange import hooks
from repeat import set_prefix


def pack(x):
    return base64.b64encode(x.float().contiguous().cpu().numpy().astype("<f4").tobytes()).decode("ascii")


def norm_parameters(model, norm):
    g = norm.weight.double()
    if model.key == "q35s":
        return g+1., norm.eps
    return g, norm.variance_epsilon


def inputs(t):
    """Centered head changes, prior to the output projection."""
    v = t.head.double()
    left = v[1:91]-v[1:91].mean(0)
    right = v[91:]-v[91:].mean(0)
    reads = []
    for h in (t.h, t.j):
        z = torch.zeros_like(right)
        z[:, h] = right[:, h]
        reads.append(z)
    A = torch.cat([left, *reads]).flatten(1)
    assert torch.allclose(A.sum(0), torch.zeros_like(A[0]), atol=1e-10)
    return F.linear(A, t.att.o_proj.weight.double()).T


def contractions(t, x0, channels, b, d):
    model = t.model
    C = [b]
    factors = {}
    for i, units in channels.items():
        layer = model.layers[i]
        mlp = layer.mlp
        col = torch.as_tensor(units, device="cuda", dtype=torch.long)
        C.append(mlp.down_proj.weight.index_select(1, col).double())
        scale, eps = norm_parameters(model, layer.post_attention_layernorm)
        x = x0[i]["x"][0].double()
        transforms = torch.stack([m.weight.index_select(0, col).double() * scale
                                  for m in (mlp.gate_proj, mlp.up_proj)])
        factors[i] = (x, eps, transforms)
    A = torch.cat(C, 1)
    dim, q = A.shape
    assert q == 236
    data = dict(channels=coordinates(channels))
    def add(k, v):
        data[k] = v.cpu().numpy()
    add("gram", (A.T@A)/dim)
    add("digit", d@A)
    add("offset", d@x0[t.merge]["last"][0].double())
    for i, (x, eps, transforms) in factors.items():
        key = str(i)
        add("den"+key, torch.mean(x*x)+eps)
        add("cross"+key, x@A/dim)
        add("base"+key, transforms@x)
        add("connections"+key, transforms.flatten(0, 1)@A)
    return A, data


def explicit(t, x0, start, mask, dtype):
    """Independent calculation in the full width, using uncontracted weights."""
    delta = start.to(dtype)
    actual = []
    for i, units in mask.items():
        layer = t.model.layers[i]
        mlp = layer.mlp
        if units == []:
            continue
        cols = slice(None) if units is None else units
        scale, eps = norm_parameters(t.model, layer.post_attention_layernorm)
        x = x0[i]["x"][0].to(dtype)
        inp = torch.cat([x[None], x[None]+delta])
        z = inp*torch.rsqrt(inp.square().mean(-1, keepdim=True)+eps)*scale.to(dtype)
        g = F.linear(z, mlp.gate_proj.weight[cols].to(dtype))
        u = F.linear(z, mlp.up_proj.weight[cols].to(dtype))
        act = F.silu(g)*u
        change = act[1:]-act[0]
        delta = delta+F.linear(change, mlp.down_proj.weight[:, cols].to(dtype))
        if dtype == torch.float64:
            actual.append(change)
    return delta, torch.cat(actual, 1) if actual else None


def module_path(t, x0, start, mask):
    """Native bfloat16 MLPs with non-selected activations held at the anchor."""
    delta = start.float()
    recorded = []
    for i, channels in mask.items():
        layer = t.model.layers[i]
        q = x0[i]["x"][0]
        x = torch.cat([q[None], (q.float()+delta).bfloat16()])
        def change(m, args):
            z = args[0]
            a = z[0:1].expand_as(z).clone()
            a[:, channels] = z[:, channels]
            recorded.append(a[1:, channels].float()-a[0, channels].float())
            return (a,)
        with hooks() as add:
            add(layer.mlp.down_proj, change, pre=True)
            out = x + layer.mlp(layer.post_attention_layernorm(x))
        delta = out[1:].float()-out[0].float()
    return delta, torch.cat(recorded, 1)


def observed(t, baseline, joint, mask):
    """Reference activations in the fully responsive fixed-prompt model."""
    changes = []
    for i, channels in mask.items():
        mlp = t.model.layers[i].mlp
        z = torch.cat([baseline[i]["z"][:1], joint[i]["z"]])
        def record(m, args):
            v = args[0][:, channels].float()
            changes.append(v[1:]-v[0])
        with hooks() as add:
            add(mlp.down_proj, record, pre=True)
            mlp(z)
    return torch.cat(changes, 1)


def calculate(t, masks, prior, pilot):
    t.nums, t.mult = torch.tensor(ALL, device="cuda").T
    s = t.model
    sel = masks["128"]
    anchor = t.tables()["mean"]
    _, joint = t.inputs(variants(s.key)["pair"])
    # Keep a separate table for each operand before the second test.
    b = inputs(t)
    gain, _ = norm_parameters(s, s.m.model.norm)
    d = s.m.lm_head.weight[s.digits].double()*gain
    d = d-d.mean(0)
    x0 = t.trace(anchor)
    t.background = t.backgrounds[t.merge]
    t.kw = {j: v for j, v in t.kw.items() if j > t.merge}
    A, arrays = contractions(t, x0, sel, b, d)
    h = Circuit(arrays)
    rs, coordinates = h.run(*np.asarray(ALL).T)
    head = b[:, t.nums-10]+b[:, 89+t.mult]+b[:, 98+t.mult]
    assert torch.allclose(head.T, torch.as_tensor(h.start(*np.asarray(ALL).T), device="cuda")[:, :108]@b.T,
                          atol=1e-12, rtol=1e-12)
    actual_delta, original_channels = explicit(t, x0, head.T, sel, torch.float64)
    original_scores = (actual_delta+x0[t.merge]["last"][0].double()) @ d.T
    errors = {}
    for field, ref, prediction in (("channels", original_channels, coordinates[:, 108:]),
                                   ("scores", original_scores, rs),
                                   ("residual", actual_delta, coordinates@A.T.cpu().numpy())):
        residual = ref.cpu().numpy()-prediction
        errors[field] = float(np.max(abs(residual)))
        assert np.allclose(residual, 0., atol=1e-7), errors
    assert np.array_equal(original_scores.argmax(1).cpu().numpy(), rs.argmax(1))
    native, display = module_path(t, x0, head.T, sel)
    bank = x0[t.merge]
    # Only layers above the selected range respond after this point.
    replay = {}
    for tag, delta in (("reduced", actual_delta), ("module", native)):
        replay[tag] = t.replay(bank, delta.float())
    settings = {}
    for label, units in masks.items():
        if pilot and label not in ("8", "128", "all"):
            continue
        delta, _ = explicit(t, x0, head.T, units, torch.float32)
        raw = (delta.double()+bank["last"][0].double())@d.T
        settings[label] = raw.cpu().tolist()
    # Verify the projections against the independently archived digit maps.
    assert np.allclose(arrays["digit"][:, 108:], prior, rtol=1e-5, atol=1e-5)
    joint_bank = t.trace(joint)
    genuine = observed(t, x0, joint_bank, sel)
    last = joint_bank[t.merge]["last"]
    ids, digits = [], []
    for n, batch in t.fill(last):
        pred, logit = t.score(batch)
        ids += pred[:n].tolist()
        digits += logit[:n].tolist()
    assert len(ids) == len(ALL)
    result = dict(joint=dict(ids=ids, logits=digits, channels=pack(genuine)),
                  module=pack(display), replay=replay, settings=settings,
                  errors=errors, score=original_scores.cpu().tolist())
    return arrays, result


@torch.inference_mode()
def main(key, bs, tags):
    from factors import Rule
    torch.set_float32_matmul_precision("highest")
    s = Model(key)
    masks = select(key)
    for p in tags or list(PROMPTS):
        pilot = p == "pilot"
        fmt = "original" if pilot else p
        set_prefix(s, PROMPTS[fmt])
        look = lookups(s, 90)
        for bg, pair in BACKGROUNDS.items():
            tag = name(key, fmt, bg)
            if not pilot and (DATA/(tag+".json.gz")).is_file():
                continue
            t = Merges(s, pair, bs, look)
            r = Rule(tag)
            ids = [(i-r.blocks[0])*r.width+c for i, c in coordinates(masks["128"])]
            arrays, records = calculate(t, masks, r.w[:, ids], pilot)
            records.update(meta=s.meta(), reference=pair, site=SITES[key], bs=bs, cases=ALL,
                           masks=masks, lookup_bs=90)
            print(tag, records["errors"], time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
            if pilot:
                print("pilot passed", flush=True)
                return
            save(tag, arrays, records)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
