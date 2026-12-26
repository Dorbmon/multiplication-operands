"""Check the MLP expansion, evaluate free outputs and score paired differences."""
import json

import numpy as np

from nonlinear import BUDGETS, BUDGET, METHODS, LAYERS, load, names
from report import INDEX, TEST, TWO, TARGET, alphabet, estimates, hit, labels, number, rows_equal
from settings import DATA, HERE, ROOT, TAGS, development, grid, snapshot, test


def inspect():
    evidence = snapshot("derivation")
    assert evidence["dev"] == development()
    prior = snapshot("selection")
    audit = {}
    with np.load(DATA/"derivatives.npz", allow_pickle=False) as f:
        for i in LAYERS:
            k = str(i)
            obj = evidence["checks"][k]
            entries = obj["order"]
            assert set(entries) == {"response", *METHODS}
            for s, cols in entries.items():
                assert len(set(cols)) == len(cols) == (max(BUDGETS) if s == "response" else BUDGET)
                assert min(cols) >= 0 and max(cols) < 4864
                if s != "response":
                    old = prior["order"][k]["norm" if s == "change" else s]
                    assert cols == old[:BUDGET]
            active = entries["response"][:BUDGET]
            assert np.array_equal(f["channels"+k], np.sort(active))
            frac = [obj["fraction"][str(c)] for c in BUDGETS]
            assert frac[0] == 0 and frac[-1] < 1 and np.all(np.diff(frac) > 0)
            maxima = np.max(obj["errors"], axis=0)
            assert np.all(maxima < [1.e-8, 1.e-9, 1.e-6])
            assert f["jac"+k].shape == (4, 896, 896) and f["jac"+k].dtype == np.float16
            assert f["down"+k].shape == (BUDGET, 896)
            audit[k] = dict(overlap={m: len(set(active)&set(entries[m])) for m in METHODS},
                            first=active[:5], fraction=obj["fraction"][str(BUDGET)],
                            errors=maxima.tolist(), channel3533=3533 in active)
    return audit


def score(tag):
    data = snapshot("nonlinear_"+tag)
    original = snapshot("outputs_"+tag)
    assert data["rows"] == test() and original["rows"] == grid()
    assert tag == original["tag"] == data["tag"] and data["direct_error"] < 1.e-8
    assert list(data["tests"]) == names() and data["tests"]["size128"] == data["ids"]
    arms = {name: np.asarray(y) for name, y in data["tests"].items()}
    arms["teacher"] = np.asarray(original["teacher"]["ids"])[INDEX]
    arms["fitted"] = np.asarray(original["decoder"]["ids"])[INDEX]
    arms["packed"] = np.asarray(data["packed"])
    for x in arms.values():
        assert x.shape == (539, 4) and x.dtype.kind in "iu" and x.min() >= 0 and x.max() <= 10
    assert np.array_equal(arms["no7"].reshape(-1, 4), np.repeat(
        arms["no7"][np.unique(TEST[:, 0], return_index=True)[1]],
        np.unique(TEST[:, 0], return_counts=True)[1], axis=0))
    for key, label in [("scores", "size128"), ("packed_scores", "packed")]:
        logits = np.asarray(data[key])
        assert logits.shape == (539, 4, 11) and np.isfinite(logits).all()
        assert np.array_equal(logits.argmax(2), arms[label])
    # Check every rounded prediction and logit independently of the inference package.
    d = load(source=DATA/("decoder_"+tag+".npz"))
    y, z = d.generate(*TEST.T)
    assert np.array_equal(y, arms["packed"]) and np.max(np.abs(z-data["packed_scores"])) < 1.e-8
    arms["full"] = alphabet(data["vocab"])
    assert ((arms["full"] < 0) | (arms["full"] == arms["size128"])).all()
    out = dict(direct=data["direct_error"], arms={}, paired={})
    ref = arms["teacher"]
    good = hit(ref)
    truth = labels(TARGET)
    hits = {}
    for k, y in arms.items():
        hits[k] = right = hit(y)
        valid = y == 10
        length = np.where(valid.any(1), valid.argmax(1), 4)
        same = rows_equal(y, ref)
        assert not np.any(same & (right != good))
        out["arms"][k] = dict(hit=number(right), two=number(right & TWO), three=number(right & ~TWO),
                              lead=number(y[:, 0] == truth[:, 0]), width=number(length == np.where(TWO, 2, 3)),
                              agreement=number(same), both=number(right & good),
                              same_error=number(same & ~good), deviations=number(~rows_equal(y, arms["size128"])))
    for k, ok in hits.items():
        out["paired"][k] = estimates(hits["size128"].astype(float)-ok)
    return out


def table(name, rows):
    target = ROOT/"tables"/("nonlinear_"+name+".tex")
    target.write_text("".join(" & ".join(map(str, row))+r" \\"+"\n" for row in rows))


def render(audit, info):
    def cells(name):
        return [r["arms"][name][k] for r in info.values()
                for k in ("lead", "width", "hit", "both", "same_error")]
    sizes = [[8*size, *cells("size"+str(size))] for size in BUDGETS]
    table("sizes", [*sizes, ["All", *cells("teacher")]])
    arms = dict(size128="Selected", fitted="Fitted", packed="Rounded", full="Vocabulary",
                change="Activity", pivot="QR", random0="Random 1", random1="Random 2", random2="Random 3",
                point="At mean", gate="Gate", cross="Product", quadratic="Quadratic",
                no7="No H7", add8="Add H8", only8="H8 for H7", noheads="No later heads")
    table("tests", [[title, *cells(k)] for k, title in arms.items()])
    layers = []
    for i in LAYERS:
        r = audit[str(i)]
        layers.append([i, f'{100*r["fraction"]:.1f}', r["overlap"]["change"], r["overlap"]["pivot"],
                       *r["first"][:3], *[s["arms"][t+str(i)]["hit"] for s in info.values()
                                          for t in ("lose", "keep", "mean")]])
    table("layers", layers)
    paired = []
    for k, title in [("size0", "Linear"), ("teacher", "All"), *list(arms.items())[1:]]:
        row = [title]
        for group in info.values():
            z = group["paired"][k]
            row.extend([z["gain"], z["loss"], *[f"{x:.1f}" for x in (z["avg"], *z["interval"])]])
        paired.append(row)
    table("paired", paired)


def main():
    audit = inspect()
    results = {tag: score(tag) for tag in TAGS}
    render(audit, results)
    (HERE/"nonlinear_results.json").write_text(json.dumps(dict(audit=audit, results=results),
                                                         allow_nan=False, indent=2)+"\n")
    for t, r in results.items():
        print(t, "direct", r["direct"], {k: x["hit"] for k, x in r["arms"].items()})


if __name__ == "__main__":
    main()
