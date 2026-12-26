"""Check branch equivalences and score both candidate donors at all layers."""
import gzip
import hashlib
import json
import sys
import numpy as np
from subtotal_plan import ROOT, DATA, KEYS, SETS, SLOTS, CONTROL, PREFIX, EXAMPLE, cases, strings, bank, sources
from checkpoints import MODELS


def read(key):
    file = DATA/("subtotal_"+key)
    item = json.loads(gzip.decompress(file.with_suffix(".json.gz").read_bytes()))
    assert item["rows"] == cases() and item["strings"] == bank(cases())
    assert item["conditions"] == list(SLOTS) and item["controls"] == CONTROL
    old = json.loads(gzip.decompress((ROOT.parent/"recent"/"data"/(key+"_dev.json.gz")).read_bytes()))["meta"]
    assert item["meta"] == dict(old, prefix=PREFIX)
    assert (old["name"], old["revision"]) == MODELS[key]
    states = np.load(file.with_suffix(".npz"))["states"]
    assert states.shape == (24, len(bank(cases())), 2, {"q25": 896, "q35s": 1024}[key])
    assert states.dtype == np.uint16 and hashlib.sha256(states.tobytes()).hexdigest() == item["hash"]
    assert np.isfinite((states.astype(np.uint32) << 16).view(np.float32)).all()
    tokens = np.array(item["tokens"])
    assert len(np.unique(tokens, axis=0)) == len(tokens)
    assert np.all(tokens[:, :-5] == tokens[0, :-5])
    for pos in (0, 1):
        for tok in np.unique(tokens[:, pos-2]):
            state = states[0, tokens[:, pos-2] == tok, pos]
            assert np.all(state == state[0])
    ab = np.array(old["digits"]+old["nl"])
    assert np.all(np.diff(ab) > 0)
    for t, text in zip(tokens, item["strings"]):
        assert (t[-4], t[-2]) == (ab[int(text[1])], ab[int(text[3])])
    rec = item["predictions"]
    assert len(rec) == 27
    ids = {k: np.array(v["ids"]) for k, v in rec.items()}
    z = {k: np.array(v["scores"]) for k, v in rec.items()}
    for k, a in ids.items():
        assert a.shape == ({"flip": 1, "iso": 3}.get(k, 7), len(cases()), 3)
        assert z[k].shape == a.shape+(11,) and np.all(np.isfinite(z[k]))
        ok = np.isin(a, ab)
        assert np.array_equal(a[ok], ab[z[k].argmax(-1)][ok])
    for raw in [ids, z]:
        assert np.array_equal(raw["0"], raw["direct"][[5, 6, 0, 0, 0, 0, 0]])
    def decode(seq):
        out = np.full(seq.shape[:-1], -1)
        ords = (seq[..., None] == ab).argmax(-1)
        for length in [1, 2]:
            ix = (np.isin(seq[..., :length], ab[:10]).all(-1) & (seq[..., 0] != ab[0])
                  & (seq[..., length] == ab[-1]))
            out[ix] = ords[..., :length][ix] @ (10**np.arange(length-1, -1, -1))
        return out
    control = dict(zip(CONTROL, decode(np.concatenate([ids[t] for t in ("direct", "flip", "iso")]))))
    results = {k: v for k, v in zip(SLOTS, decode(np.stack([ids[str(j)] for j in range(24)], 1)))}
    return control, results


def summarize(key):
    control, result = read(key)
    a, b, c, e, f, u, v, g = np.array(cases()).T
    p, q = a*b, e*f
    assert np.array_equal(q, u+v) and np.array_equal(p+c, q+g)
    base, target = p+c, q+c
    correct = dict(zip(CONTROL, [base, target, target, base, base, a*f+c, a*v+c, base, p, q, q]))
    hits = {k: control[k] == v for k, v in correct.items()}
    clean = hits["base"] & hits["mul"] & hits["add"]
    strict = clean & hits["p"] & hits["s"]
    all3 = hits["iso"] & hits["iso_p"] & hits["iso_s"]
    masks = dict(all=np.ones_like(clean), clean=clean, strict=strict, direct=all3, joint=strict & all3,
                 different=base//10 != target//10, same=base//10 == target//10)
    print(key, {k: int(v.sum()) for k, v in hits.items()}, "criteria", {k: int(v.sum()) for k, v in masks.items()})
    example = {"prompts": strings(EXAMPLE), "control": {k: int(v[cases().index(EXAMPLE)]) for k, v in control.items()},
               "results": {k: v[:, cases().index(EXAMPLE)].tolist() for k, v in result.items()}}
    out = dict(controls={k: int(v.sum()) for k, v in hits.items()}, example=example, panels={})
    for label, use in masks.items():
        def stats(v):
            assert v.shape == (24, len(cases()))
            return v[:, use].sum(axis=1).tolist()
        table = out["panels"][label] = dict(n=int(use.sum()), reversed=stats(result["reverse"] == base),
                  reversed_target=stats(result["reverse"] == target), patterns={})
        for family in SETS:
            x, y = result[family+"_p"], result[family+"_s"]
            predictions = dict(product=x == target, addition=y == target, paired=(x == target) & (y == target),
                               last=(x == a*f+c) & (y == a*v+c), both=(x == target) & (y == u*v+c),
                               fixed=(x == base) & (y == base), same=x == y, first=(x//10 == target//10) & (y//10 == target//10),
                               keep_p=x == base, keep_s=y == base, flip=(x == target) & (y == target) & (result["reverse"] == base))
            counts = {k: stats(v) for k, v in predictions.items()}
            assert np.max(np.sum([predictions[k].astype(int) for k in ["paired", "last", "both", "fixed"]], 0)) == 1
            table["patterns"][family] = counts
            if label in ("all", "strict"):
                print(label, family, "n", int(use.sum()), "maxima",
                      {k: (int(np.argmax(counts[k])), max(counts[k])) for k in ["product","addition","paired","flip","fixed"]})
    return out


def write(name, rows):
    path = ROOT.parent/"tables"/("subtotal_"+name+".tex")
    path.write_text("".join(" & ".join(map(str, row))+r" \\"+"\n" for row in rows))


def tables(data):
    overview, summary = [], []
    for k, obj in data.items():
        name = {"q25": "2.5", "q35s": "3.5"}[k]
        panels = obj["panels"]
        overview.append([name, *[obj["controls"][t] for t in CONTROL],
                         *[panels[t]["n"] for t in ["clean", "strict", "direct", "joint"]]])
        rows = []
        for i in range(24):
            r = [i, panels["all"]["reversed"][i]]
            for f in SETS:
                a = panels["all"]["patterns"][f]
                r.extend(a[t][i] for t in ["product", "addition", "paired", "last", "both", "fixed"])
            rows.append(r)
        write("scan_"+k, rows)
        for f in SETS:
            sel = int(np.argmax(panels["all"]["patterns"][f]["paired"]))
            for t, l in zip(["all", "clean", "strict", "direct", "joint", "different", "same"],
                            ["All", "Clean", "Strict", "Isolated", "Both", "Change", "Keep"]):
                a = panels[t]["patterns"][f]
                best = int(np.argmax(a["paired"]))
                summary.append([name, f.capitalize(), l, panels[t]["n"], sel,
                                *[a[s][sel] for s in ["product", "addition", "paired", "flip", "last", "both", "fixed"]],
                                best, a["paired"][best]])
    write("endpoints", overview)
    write("summary", summary)


def main(partial):
    data = {k: summarize(k) for k in KEYS if not partial or (DATA/("subtotal_"+k+".json.gz")).exists()}
    tables(data)
    (ROOT/"subtotal.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main("--partial" in sys.argv)
