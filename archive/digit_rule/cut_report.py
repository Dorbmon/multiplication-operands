"""Recover the early-channel and residual tests with matched sites."""
import base64
import json
import sys

import numpy as np

from cut_plan import FORMULAS, PATHS, conditions
from edits import read_record
from factors import DATA, ROOT, Rule
from scoring import load
from transport_plan import FORMATS, comparison_rows, prior_masks

CODE = {"original": "O", "fresh": "F", "times": "X"}
CONTRASTS = (
    ("estimate_early", "estimate_selected"), ("estimate_early", "additive_early"),
    ("estimate_early", "adjusted_early"), ("estimate_early", "left_wrong_early"),
    ("estimate_early", "fix_selected"), ("estimate_early", "fix_all"),
    ("estimate_early", "read_last"), ("estimate_early", "after19_estimate"),
    ("after19_estimate", "after19_length"), ("both_estimate", "both_length"),
    ("norm_estimate", "skip_estimate"), ("norm_estimate", "norm_length"),
    ("both_estimate", "norm_estimate"), ("both_estimate", "skip_estimate"),
    ("after19_estimate", "both_estimate"), ("copy_all", "copy_selected"))
SHORT = {k: label for k, label in zip(
    ("clean", "target", "sham", "natural", "read", "later", "identity", "hold_union",
     "estimate_selected", "estimate_early", "additive_early", "adjusted_early", "left_wrong_early",
     "centered_early", "opposite_early", "observed_early", "hold_early", "through16", "through17",
     "through18", "fix_all", "copy_all", "fix_selected", "copy_selected", "fix_rest", "copy_rest",
     "read_last", "no_later"),
    ("Ordinary", "Alternative", "Sham", "Natural", "Read", "Later", "Identity", "Hold union",
     "Through 20", "Early", "Add", "Size", "Other", "Mixed", "Reverse", "Observed", "Hold early",
     "Through 16", "Through 17", "Through 18", "Fix all", "Copy all", "Fix 45", "Copy 45",
     "Fix rest", "Copy rest", "Read last", "No later"))}
for k, label in zip(FORMULAS, ("full", "add", "size", "mixed", "other")):
    for h, head in zip(PATHS, ("After 19", "Both", "Norm", "Skip", "After 20")):
        SHORT[h+"_"+k] = head+" "+label
assert set(SHORT) == set(conditions())


def count(v):
    return int(np.count_nonzero(v))


def audit(tag, obj, reference, sets):
    assert obj["bs"] == reference["bs"] == 4
    assert obj["meta"] == reference["meta"] == dict(load("q25_dev")["meta"], prefix=FORMATS[tag][0])
    assert obj["operator"] == reference["operator"] == FORMATS[tag][1]
    assert obj["cases"] == reference["cases"] == comparison_rows()
    assert obj["masks"] == reference["masks"] == {str(k): v for k, v in sets.items()}
    assert obj["right"] == reference["right"]
    assert obj["arms"] == json.loads(json.dumps(conditions())) and list(obj["arms"]) == list(conditions())
    common = [k for k in obj["arms"] if k in reference["arms"]]
    assert len(common) == 10
    assert all(obj["arms"][k] == reference["arms"][k] for k in common)
    digits = np.asarray(obj["meta"]["digits"])
    assert len(obj["parts"]) == len(reference["parts"])
    size = len(obj["cases"])
    for j, (p, q) in enumerate(zip(obj["parts"], reference["parts"])):
        n = min(4, size-4*j)
        y = np.asarray(p["ids"])
        z = np.asarray(p["logits"])
        assert y.shape == (len(conditions()), n, 4) and y.min() >= 0
        assert z.shape == (len(conditions()), n, 10) and np.isfinite(z).all()
        numeric = np.isin(y[:, :, 0], digits)
        assert np.array_equal(y[:, :, 0][numeric], digits[z.argmax(-1)[numeric]])
        assert len(base64.b64decode(p["geometry"], validate=True)) == 4*n*49
        assert len(base64.b64decode(p["final"], validate=True)) == 4*n*45
        for field in ("ids", "logits"):
            a = dict(zip(obj["arms"], p[field]))
            b = dict(zip(reference["arms"], q[field]))
            assert all(a[k] == b[k] for k in common)
            if field == "logits":
                assert a["no_later"] == a["after19_estimate"]
        assert p["channels"] == q["channels"]


def compare_vectors(t, y):
    """Residual or channel geometry with sums over all jointly evaluated rows."""
    a, b = np.linalg.norm(t), np.linalg.norm(y)
    return dict(scale=float(b/a), cosine=float((t*y).sum()/(a*b)), error=float(np.linalg.norm(t-y)/a))


def geometry(obj, sets, n, b, d):
    def unpack(key, m):
        a = [np.frombuffer(base64.b64decode(key(p)), dtype="<f4") for p in obj["parts"]]
        x = np.concatenate(a).reshape(len(n), m).astype(float)
        assert np.isfinite(x).all()
        return x
    gram = unpack(lambda p: p["geometry"], 49).reshape(-1, 7, 7)
    assert np.allclose(gram, gram.transpose(0, 2, 1))
    assert np.allclose(gram[:, 2], gram[:, 3]+gram[:, 5], rtol=1.e-4, atol=5.e-4)
    assert np.allclose(gram[:, 2, 2], gram[:, 4, 4], rtol=1.e-4)
    total = gram.sum(0)
    names = ("early", "read", *FORMULAS)
    groups = {}
    for i in (0, 1):
        obs = groups[names[i]] = {}
        for j in range(7):
            if i == j:
                continue
            a, b2, c = total[i, i], total[j, j], total[i, j]
            obs[names[j]] = dict(scale=float(np.sqrt(b2/a)), cosine=float(c/np.sqrt(a*b2)),
                                 error=float(np.sqrt((a+b2-2*c)/a)))
    cols = sets[20]["union"]
    select = np.isin(cols, sets[20]["selected"])
    seen = unpack(lambda p: p["channels"]["20"], len(cols))[:, select]
    run = unpack(lambda p: p["final"], 45)
    right = np.asarray(obj["right"]["20"])[:, select]
    r = Rule("q25_original_small")
    k, u = [r.raw[t+"20"][:, sets[20]["selected"]].astype(float) for t in ("g", "u")]
    df = lambda x: x[d+89]-x[b+89]
    pred = right[d-1] - right[b-1] + k[n-10]*df(u) + u[n-10]*df(k)
    groups["last"] = dict(early=compare_vectors(seen, run), pred=compare_vectors(seen, pred))
    return groups


def examine(fmt):
    obj = read_record("cut_q25_"+fmt)
    ref = read_record("transport_q25_"+fmt)
    sets = prior_masks("q25")
    audit(fmt, obj, ref, sets)
    n, b, d = np.asarray(obj["cases"]).T
    digits = np.asarray(obj["meta"]["digits"])
    def ans(prod):
        return np.asarray([[*digits[[int(v) for v in str(x)]], *obj["meta"]["nl"]] for x in prod])
    target = ans(n*d)
    values = np.concatenate([np.asarray(part["ids"]) for part in obj["parts"]], axis=1)
    ids = dict(zip(conditions(), values))
    ok = (ids["clean"] == ans(n*b)).all(1) & (ids["target"] == target).all(1)
    assert np.array_equal(ok[200::2], ok[201::2])
    correct = {k: np.all(r == target, 1) for k, r in ids.items()}
    result = dict(geometry=geometry(obj, sets, n, b, d))
    rows = np.arange(len(n))
    for name, take in (("initial", rows < 200), ("extra", rows >= 200)):
        mask = ok & take
        left, ix = np.unique(n[mask], return_inverse=True)
        v = result[name] = dict(eligible=count(mask), size=count(take), left=len(left), results={}, contrasts={})
        weights = np.random.default_rng(132311).multinomial(len(left), np.ones(len(left))/len(left), 10000)
        den = weights @ np.bincount(ix)
        for code, pred in correct.items():
            out = v["results"][code] = dict(hits=count(mask & pred), raw=count(take & pred),
                           first=count(mask & (ids[code][:, 0] == target[:, 0])))
            if name == "extra":
                out["pairs"] = count(mask[200::2] & pred[200::2] & pred[201::2])
        for p, q in CONTRASTS:
            delta = correct[p][mask].astype(int)-correct[q][mask]
            boot = weights @ np.bincount(ix, weights=delta)/den
            v["contrasts"][p+"-"+q] = dict(wins=count(delta > 0), losses=count(delta < 0),
                                  difference=float(delta.mean()), ci=np.quantile(boot, [.025, .975]).tolist())
        print(fmt, name, count(mask), *[k+"="+str(v["results"][k]["hits"]) for k in
            ("read", "estimate_early", "adjusted_early", "fix_all", "fix_selected", "copy_all", "copy_selected",
             "read_last", "after19_estimate", "both_estimate", "norm_estimate", "skip_estimate", "after19_length")])
    return result


def save(name, body):
    p = ROOT.parent / "tables" / ("cut_"+name+".tex")
    p.write_text("".join(" & ".join(map(str, t)) + r" \\" + "\n" for t in body))


def tables(data):
    rows = []
    for name in conditions():
        row = [SHORT[name]]
        for t in data.values():
            for case, keys in (("initial", ("hits", "raw")), ("extra", ("hits", "raw", "pairs"))):
                row.extend(t[case]["results"][name][k] for k in keys)
        rows.append(row)
    save("all", rows)
    diffs = []
    for p, q in CONTRASTS:
        row = [SHORT[p], SHORT[q]]
        for t in data.values():
            u = t["extra"]["contrasts"][p+"-"+q]
            row.extend([u["wins"], u["losses"], *[f"{v*100:.1f}" for v in u["ci"]]])
        diffs.append(row)
    save("changes", diffs)
    geo = []
    for fmt, t in data.items():
        g = t["geometry"]
        for stage, test in (("early", "estimate"), ("read", "estimate"), ("read", "early"),
                            ("last", "pred"), ("last", "early")):
            geo.append([CODE[fmt], stage.capitalize(), test.capitalize()] +
                       [f"{g[stage][test][k]:.3f}" for k in ("cosine", "error", "scale")])
    save("geometry", geo)


def main(partial=False):
    data = {fmt: examine(fmt) for fmt in FORMATS if not partial or (DATA/f"cut_q25_{fmt}.json.gz").is_file()}
    if len(data) == len(FORMATS):
        tables(data)
    (ROOT / "cut_results.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main("--partial" in sys.argv)
