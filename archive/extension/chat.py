"""Apply the original chat intervention to the new recipient panel."""

import sys, json, torch
from chat_runtime import Runtime, Fact
from study import panel, save

key = sys.argv[1]
name, revision = json.load(open("../data/protocol.json"))["models"][key]
rt = Runtime(name, revision, "cuda", True)
rt.mode = "chat"
rt.load_weights()
decoder = rt.model.model
if hasattr(decoder, "language_model"):
    decoder = decoder.language_model
layers = decoder.layers
mid, late = len(layers) // 2 - 1, 2 * len(layers) // 3 - 1
scan = len(sys.argv) > 2 and sys.argv[2] == "scan"
cases = panel("mul")[: 40 if scan else 160]
facts = sorted({tuple(f) for c in cases for f in [c["base"], c["local"], *c["donors"]]})
cache = {i: {} for i in (range(len(layers)) if scan else [mid, late])}
unit = [f for f in facts if f[0] < 10]
inputs, rhs = rt.batch([Fact(*f) for f in facts], "rhs")
suffix = inputs.input_ids.shape[1] - rhs
assert suffix.unique().numel() == 1
width = int(suffix[0])
assert inputs.input_ids[:, -width + 1 :].unique(dim=0).shape[0] == 1


def hidden(h):
    return h[0] if isinstance(h, tuple) else h


def capture(i):
    def hook(mod, args, out):
        cache[i].update(zip(unit, hidden(out)[:, -width:].float().clone()))

    return hook


handles = [layers[i].register_forward_hook(capture(i)) for i in cache]
rt.model(**rt.batch([Fact(*f) for f in unit])[0], use_cache=False, logits_to_keep=1)
for h in handles:
    h.remove()


def run(jobs, i=None):
    result = []
    for offset in range(0, len(jobs), 32):
        chunk = jobs[offset : offset + 32]
        if i is not None:
            delta = torch.stack([cache[i][d] - cache[i][l] for _, d, l in chunk])

            def patch(mod, args, out):
                handle.remove()
                h = hidden(out).clone()
                h[:, -width:] = (h[:, -width:].float() + delta).to(h.dtype)
                return (h, *out[1:]) if isinstance(out, tuple) else h

            handle = layers[i].register_forward_hook(patch)
        result.extend(rt.generate([Fact(*f) for f, _, _ in chunk], return_ids=True))
    return result


data = dict(
    model=name,
    revision=revision,
    task="mul",
    cases=cases,
    facts=facts,
    depth=len(layers),
    device=torch.cuda.get_device_name(),
    width=width,
)
jobs = [
    (tuple(c["base"]), tuple(d), tuple(c["local"])) for c in cases for d in c["donors"]
]
data["clean"] = run([(f, None, None) for f in facts])
data["matched"] = run(jobs)
data["sham"] = run([(f, l, l) for f, d, l in jobs], mid)
for site, i in [(str(i), i) for i in cache] if scan else [("mid", mid), ("late", late)]:
    data[site + "_base"] = run(jobs, i)
    data[site + "_local"] = run([(l, d, l) for f, d, l in jobs], i)
    print(key, site, flush=True)
    save(("scan_" if scan else "chat_") + key + ".json", data)
