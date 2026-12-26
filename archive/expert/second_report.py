"""Exact conditional transfer, all paths, and effects averaged over insertion orders."""
import base64
import gzip
import json
import math
import sys
from functools import lru_cache

import numpy as np

from second_plan import BITS, REF, DATA, ROOT, PROMPTS, data, count_bits, best, select, grid
from joint_report import count, sampling


@lru_cache
def flips(j):
    off = np.array([m for m in range(512) if not (m >> j) & 1])
    on = off | (1 << j)
    weights = np.array([1/(9*math.comb(8, count_bits(m))) for m in off])
    assert len(off) == 256 and abs(weights.sum()-1) < 1.e-12
    return off, on, weights


def allocate(vals):
    assert vals.ndim == 2 and vals.shape[0] == 512
    terms = []
    for i in range(9):
        off, on, weights = flips(i)
        terms.append(weights @ (vals[on]-vals[off]))
    delta = vals[-1]-vals[0]
    assert np.max(np.abs(sum(terms)-delta)) < 1.e-8
    return terms


def read(tag):
    item = json.loads(gzip.decompress((DATA/("second_"+tag+".json.gz")).read_bytes()))
    meta, indices, first, g, never, original, ref_scores = data(tag)
    assert item["bits"] == BITS and item["reference"] == REF and item["bs"] == 80
    assert item["tag"] == tag and item["meta"] == meta and item["first"] == first.tolist()
    assert item["index"] == indices.tolist() and item["levels"] == g.tolist()
    assert len(item["groups"]) == math.ceil(len(indices)/80)
    numbers, scores = [], []
    for j, part in enumerate(item["groups"]):
        n = part["n"]
        assert n == min(80, len(indices)-80*j)
        numbers.append(np.frombuffer(base64.b64decode(part["ids"]), dtype="<i4").reshape(512, n))
        bits = np.frombuffer(base64.b64decode(part["logits"]), dtype="<u2").reshape(512, n, 10)
        scores.append((bits.astype("<u4") << 16).view("<f4"))
    y = np.concatenate(numbers, axis=1)
    z = np.concatenate(scores, axis=1)
    assert np.isfinite(z).all() and y.min() >= 0
    assert np.array_equal(y[REF], original) and np.array_equal(z[REF], ref_scores)
    digits = np.array(meta["digits"])
    ok = np.isin(y, digits)
    assert np.array_equal(y[ok], digits[z.argmax(-1)[ok]])
    left = np.array(grid())[indices, 0]
    return y, z, digits, left, never


def evaluate(tag, frozen=None):
    y, z, digits, left, never = read(tag)
    neq = y[-1] != y[0]
    agree = ~neq
    hit = y == y[-1]
    scores = np.stack([hit[:, neq].sum(1), hit[:, agree].sum(1)], -1).tolist()
    changed, unchanged = scores[-1]
    assert scores[0] == [0, unchanged]
    fit = select(scores, changed, unchanged)
    if frozen is None:
        frozen = fit
    valid = np.isin(y[0], digits) & np.isin(y[-1], digits)
    use = valid & neq
    idx = np.flatnonzero(use)
    top = z[REF].argmax(-1)
    gaps = z[:, idx, top[-1, idx]].astype(float)-z[:, idx, top[0, idx]].astype(float)
    assert (gaps[-1] >= 0).all() and (gaps[0] <= 0).all()
    terms = allocate(gaps)
    accuracy = allocate(hit.astype(float)*100)
    share = sampling(left[use])
    report = sampling(left)
    statistic = sampling(left[neq])

    def summary(m):
        return dict(mask=m, count=count_bits(m), bits=[b for i, b in enumerate(BITS) if (m >> i) & 1],
                    changed=scores[m][0], same=scores[m][1], all=sum(scores[m]),
                    more=count(hit[m] & never), keep=count(never),
                    agreement=report(100.*hit[m]), retain=statistic(100.*hit[m, neq]),
                    gap=share(gaps[m]-gaps[0]))

    result = dict(total=len(left), changed=changed, same=unchanged, numeric=len(idx),
                  margin=share(gaps[-1]-gaps[0]), choice=summary(fit), frozen=summary(frozen),
                  masks=scores, overview={}, by_size=[], entries={})
    for name, mask in zip(("Text", "X", "V", "Both", "Transfer", "Complement"), [*REF, frozen, 511-frozen]):
        result["overview"][name] = summary(mask)
    for k in range(10):
        pool = [m for m in range(512) if count_bits(m) == k]
        op = best(pool, scores)
        total = max(pool, key=lambda m: (sum(scores[m]), scores[m][0], -m))
        result["by_size"].append(dict(best_change=summary(op), best_total=summary(total), settings=len(pool),
              passing=sum(100*scores[m][0] >= 95*changed and 100*scores[m][1] >= 99*unchanged for m in pool)))
    for i, bit in enumerate(BITS):
        off, on, _ = flips(i)
        alone, omit = 1 << i, 511-(1 << i)
        diff = (y[off] != y[on])
        value = dict(alone=summary(alone), omit=summary(omit), change=report(100.*np.mean(diff, 0)),
                     at_least_one=count(np.any(diff, 0)), all=count(np.all(diff, 0)),
                     direct=share(gaps[alone]-gaps[0]), last=share(gaps[-1]-gaps[omit]),
                     margin=share(terms[i]), contribution=report(accuracy[i]))
        result["entries"][bit] = value
    print(tag, "n", len(left), "changed", changed, "numeric", len(idx), "fixed", frozen, "best", fit)
    print([(k, v["changed"], v["same"]) for k, v in result["overview"].items()])
    for k, v in result["entries"].items():
        print(k, v["alone"]["changed"], v["omit"]["changed"],
              [round(v[q][0], 3) for q in ("change", "margin", "contribution")])
    return result


def render(data):
    base, main, size, attr = [], [], [], []

    def fmt(x):
        return f'{x:.2f}'
    for tag, stats in data.items():
        prefix = "O" if tag == "original" else "F"
        for k, v in stats["overview"].items():
            base.append([prefix, k, v["mask"], v["count"], v["all"], v["changed"], v["same"],
                         v["more"], *[fmt(t) for t in v["retain"]], fmt(v["gap"][0])])
        for k, v in stats["entries"].items():
            main.append([prefix, k, v["alone"]["changed"], v["alone"]["same"], v["omit"]["changed"],
                         v["omit"]["same"], v["at_least_one"], *map(fmt, v["change"])])
            attr.append([prefix, k, fmt(v["direct"][0]), fmt(v["last"][0]), *map(fmt, v["margin"]),
                         *map(fmt, v["contribution"])])
        for k, v in enumerate(stats["by_size"]):
            size.append([prefix, k, v["settings"], v["passing"],
                         *[v[which][t] for which in ["best_change", "best_total"]
                           for t in ["mask", "all", "changed", "same"]]])
    for key, rows in dict(overall=base, paths=main, size=size, allotment=attr).items():
        dest = ROOT.parent/"tables"/("second_"+key+".tex")
        dest.write_text("".join(" & ".join(map(str, row))+r" \\"+"\n" for row in rows))


def main(partial=False):
    out = {}
    for tag in PROMPTS:
        if partial and not (DATA/("second_"+tag+".json.gz")).is_file():
            continue
        frozen = None if tag == "original" else out["original"]["choice"]["mask"]
        out[tag] = evaluate(tag, frozen)
    if len(out) == len(PROMPTS):
        render(out)
    (ROOT/"second_results.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main("--partial" in sys.argv)
