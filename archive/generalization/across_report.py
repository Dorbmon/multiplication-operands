"""Exact answers, transfer of errors and matched comparisons on unseen long inputs."""
import gzip
import json
import sys
import numpy as np

from across_plan import ROOT, DATA, SITES, arms, bank, common, panel, mates
from checkpoints import MODELS, PREFIX
from identity_plan import discovery

NAMES = {"q25": "2.5", "q35s": "3.5", "q4": "4"}
PANELS = {"all": "All", "more": "Longer", "equal": "Same", "clean": "Clean", "common": "Shared",
          "other": "$b>1$", "long_clean": "Longer clean", "sample_more": "Shared long"}
LABELS = dict(other="Rest", same="Keep", once="First", later="Later", held="Hold",
              short="Short", long="Long", both="Two", one="One", two="Second",
              team="Group", next="A31", base="Base", target="True")


def unpack(key):
    obj = json.loads(gzip.decompress((DATA/("across_"+key+".json.gz")).read_bytes()))
    s, team, m = SITES[key]
    assert obj["sites"] == ([s, 31] if key == "q4" else [s])
    assert obj["key"] == key and obj["team"] == team and obj["relay"] == m
    assert obj["cases"] == panel(key) and obj["bank"] == bank(key)
    assert obj["names"] == arms(key) and obj["twins"] == mates(key)
    meta = obj["meta"]
    dev = ROOT.parent/"recent"/"data"/(key+"_dev.json.gz")
    assert meta == json.loads(gzip.decompress(dev.read_bytes()))["meta"]
    assert (meta["name"], meta["revision"]) == MODELS[key] and meta["prefix"] == PREFIX
    assert meta["dtype"] == "bfloat16" and not meta["bos"]
    for i in obj["sites"]:
        v = np.array(obj["values"][str(i)], dtype=np.float32).reshape(len(bank(key)), -1)
        assert np.isfinite(v).all() and not np.any(v.view(np.uint32) & 65535)
        assert len(np.unique(v, axis=0)) == len(bank(key))
    groups = obj["groups"]
    count, bs = len(obj["cases"]), obj["bs"]
    assert len(groups) == (count+bs-1)//bs
    for j, a in enumerate(groups):
        assert np.shape(a["ids"]) == (len(arms(key)), min(bs, count-bs*j), 5)
    arr = np.concatenate([g["ids"] for g in groups], 1)
    scores = np.concatenate([g["scores"] for g in groups], 2).transpose(1, 2, 0, 3)
    assert scores.shape == arr.shape+(11,) and np.isfinite(scores).all()
    lut = np.array(meta["digits"]+meta["nl"])
    assert np.all(np.diff(lut) > 0)
    inside = np.isin(arr, lut)
    assert np.array_equal(lut[scores.argmax(-1)][inside], arr[inside])
    ids = dict(zip(arms(key), arr))
    z = dict(zip(arms(key), scores))
    for a, b, width in [("identity", "base", 5), ("once", "team", 1), ("later", "base", 1)]:
        for x in [ids, z]:
            assert np.array_equal(x[a][:, :width], x[b][:, :width])
    # The target can have three or four digits. Keep out-of-alphabet IDs
    # when comparing two actual generations, for instance after an error.
    return obj, ids, lut


def columns(z, target, lut):
    val = np.where(np.isin(z, lut), (z[..., None] == lut).argmax(-1), -1)
    numbers = np.full(len(z), -1)
    for j in [3, 4]:
        a = val[:, :j]
        ok = (np.all((0 <= a) & (a < 10), axis=1) & (a[:, 0] != 0) & (val[:, j] == 10))
        numbers[ok] = a[ok] @ (10**np.arange(j-1, -1, -1))
    # Two answer strings agree through the first newline or the budget.
    ignored = np.cumsum(target == lut[-1], axis=1) - (target == lut[-1]) > 0
    return numbers, val[:, 0], np.all(ignored | (target == z), axis=1)


def contrasts(n, d, mask, hits, comparisons):
    ix = np.flatnonzero(mask)
    _, groups = np.unique(n[ix], return_inverse=True)
    count = np.bincount(groups)
    rng = np.random.default_rng(679740)
    draws = rng.multinomial(len(count), np.ones(len(count))/len(count), size=10000).astype(float)
    weights = draws/(draws @ count)[:, None]
    results = {}
    for a, b in comparisons:
        raw = hits[a].astype(int) - hits[b]
        x = raw[ix]
        boot = weights @ np.bincount(groups, weights=x)
        lo, hi = np.percentile(boot*100, [2.5, 97.5])
        delta = {str(t): float(100*raw[mask & (d != t)].mean()) for t in np.unique(d[ix])}
        results[a+"_"+b] = dict(left=a, right=b, gains=int((x > 0).sum()), losses=int((x < 0).sum()),
                                change=float(100*x.mean()), low=float(lo), high=float(hi), omit=delta)
    return results


def evaluate(key):
    obj, ids, lut = unpack(key)
    n, b, m, d = np.array(obj["cases"]).T
    goal = n*d
    old = n*b
    lead = np.where(goal < 1000, goal//100, goal//1000)
    predictions = {}
    for name, z in ids.items():
        num, first, same = columns(z, ids["target"], lut)
        predictions[name] = dict(first=(first == lead), old=(num == old), exact=(num == goal),
                                 width=(num > 0) & ((num >= 1000) == (goal >= 1000)),
                                 matches=same, errors=same & (num != goal), canonical=num > 0)
        # Independent token-level check including stop before unused predictions.
        for j, v in enumerate(goal):
            a = [lut[int(t)] for t in str(v)]+[lut[-1]]
            assert predictions[name]["exact"][j] == np.array_equal(z[j, :len(a)], a)
    hits = {t: a["exact"] for t, a in predictions.items()}
    clean = predictions["base"]["old"] & hits["target"]
    assert not (hits["base"] & clean).any()
    subset = set(map(tuple, common()))
    shared = np.array([tuple(q) in subset for q in obj["cases"]])
    assert shared.sum() == len(subset)
    masks = dict(all=np.ones_like(n, dtype=bool), more=goal >= 1000, equal=goal < 1000,
                 clean=clean, common=shared, sample_more=shared & (goal >= 1000),
                 other=b > 1, long_clean=clean & (goal >= 1000))
    assert len(n)==1207 and shared.sum()==328 and masks["sample_more"].sum()==275
    compare = [("team", name) for name in ["other", "same", "once", "later", "held", "short"]]
    compare += [("short", "long")]
    compare += ([("both", "short"), ("both", "next")] if key == "q4" else [("team", "one"), ("team", "two")])
    report = {}
    for subset, ok in masks.items():
        assert len(np.unique(n[ok])) >= 2 and len(np.unique(d[ok])) >= 2
        results = {name: {k: int(v[ok].sum()) for k, v in a.items()} for name, a in predictions.items()}
        report[subset] = dict(count=int(ok.sum()), recipients=len(np.unique(n[ok])),
                              donors=len(set(zip(m[ok], d[ok]))), clean=int((ok & clean).sum()), results=results,
                              compared=contrasts(n, d, ok, hits, compare))
        print(key, subset, int(ok.sum()), int(clean[ok].sum()),
              " ".join(k+"="+str(r["exact"]) for k, r in results.items() if k != "identity"))
    # Identical n and d with different starting multipliers. Added
    # after the small-model observations and before running Qwen4.
    index = {(int(a), int(b0), int(y)): j for j, (a, b0, y) in enumerate(zip(n, b, d))}
    low, high = np.asarray([(index[a, one, y], index[a, h, y]) for a, one, h, y in discovery()]).T
    assert len(low) == 208 and np.all(n[low] == n[high]) and np.all(d[low] == d[high])
    assert np.array_equal(ids["target"][low], ids["target"][high])
    matched = {}
    methods = ["base", "target", "long", "short", "team", "other", "same", "held"]
    for arm in methods+(["both"]if key=="q4"else []):
        a = hits[arm]
        first = a[low]
        second = a[high]
        match = dict(one=first, alt=second)
        stats = contrasts(n[low], d[low], np.ones_like(low, dtype=bool), match, [("alt", "one")])
        matched[arm] = dict(one=int(first.sum()), alt=int(second.sum()),
                            keep1=int(predictions[arm]["old"][low].sum()),
                            keep2=int(predictions[arm]["old"][high].sum()), **stats["alt_one"])
    report["identity"] = matched
    return report


def table(name, lines):
    (ROOT.parent/"tables"/("across_"+name+".tex")).write_text("".join(
        " & ".join(map(str, row))+r" \\"+"\n" for row in lines))


def main(partial=False):
    records, overall, lengths, paired, numbers, matched = {}, [], [], [], [], []
    for key in SITES:
        if partial and not (DATA/("across_"+key+".json.gz")).is_file():
            continue
        obj = records[key] = evaluate(key)
        for t, a in obj.items():
            if t == "identity":
                for method, w in a.items():
                    matched.append([NAMES[key], LABELS[method], w["one"], w["alt"], w["keep1"], w["keep2"],
                                    w["gains"], w["losses"], *[f'{w[q]:.1f}' for q in ("change", "low", "high")]])
                continue
            y = a["results"]
            begin = [NAMES[key], PANELS[t]]
            overall.append([*begin, a["count"], a["recipients"], a["clean"], y["base"]["old"],
                            *[y[k]["exact"] for k in ("target", "long", "short", "team", "other", "same",
                                                      "once", "later", "held")]])
            names = ("next", "both") if key == "q4" else ("one", "two")
            numbers.append([*begin, a["count"], y["base"]["exact"],
                            *[y[k]["exact"] for k in (*names, "team")],
                            *[y[k]["old"] for k in ("team", "other", "same")]])
            if t in ("more", "equal"):
                for k in ("base", "target", "team", "once", "later", *names):
                    lengths.append([*begin, LABELS[k], a["count"], *[y[k][w] for w in
                                  ("first", "width", "exact", "matches", "errors", "canonical")]])
            if t not in ("all", "more", "common", "sample_more"):
                continue
            for row in a["compared"].values():
                v = row["omit"].values()
                paired.append([*begin, LABELS[row["left"]], LABELS[row["right"]], row["gains"], row["losses"],
                               *[f'{row[k]:.1f}' for k in ("change", "low", "high")],
                               f'{min(v):.1f}', f'{max(v):.1f}'])
    assert len(records) == len(SITES) or partial
    paired_all = [r for r in paired if r[1] == "All"]
    paired_more = [r for r in paired if r[1] == "Longer"]
    sample = [r for r in paired if r[1] in ("Shared","Shared long")]
    assert len(paired_all) == len(paired_more) == len(sample)//2
    for name, rows in dict(scores=overall, lengths=lengths, paired=paired_all, more=paired_more,
                           control=numbers, matched=matched, shared=sample).items():
        table(name, rows)
    (ROOT/"across.json").write_text(json.dumps(records, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main("--partial" in sys.argv)
