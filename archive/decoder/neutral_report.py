"""Compare the mean replacement to using the 261 real backgrounds individually."""
from collections import defaultdict
import json
import sys

import numpy as np

from chain_report import count, label, table
from cutset_report import fmt, verify
from neutral_plan import restrictions, controls
from settings import development, test, DATA, HERE, snapshot


NAMES = dict(constant="None", all="All", b4="Four", b8="Eight", b8_pair="Eight + two",
             b8_early="Eight + early", p90000="40", p95000="90", p99000="286",
             all_only16="16", all_only16_pair="16 + two", all_drop16="Except 16",
             all_no7="Except H7", all_no8="Except H8", all_no78="Except both")
COMPARE = [("b8","b4"), ("b8_pair","b8"), ("b8_early","b8_pair"),
           ("all_only16_pair","all_only16"), ("all_only16","all_drop16"),
           ("all_only16","b8"), ("p90000","b8"), ("p95000","p90000"),
           ("all","p99000"), ("all","all_no7"), ("all","all_no8"), ("all","all_no78")]
N, B = np.array(test()).T
M, D = np.array(development()).T[:, :, None]
GOALS = N*B
PRODUCTS = np.array([np.broadcast_to(p, (261, 539)) for p in (GOALS, N*D, M*B, M*D)])
SEPARATE = (np.diff(np.sort(PRODUCTS, axis=0), axis=0) > 0).all(0)
assert (M//10 != N//10).all()
STRICT = SEPARATE & (M % 10 != N % 10)


def through_newline(ids):
    stop = ids == 198
    return np.where(stop.cumsum(-1)-stop, -1, ids)


def decode(ids):
    # Reject prefixes, leading zeros, non-digits and missing newlines.
    a, b, c, d = np.moveaxis(ids, -1, 0)
    ok = (16 <= a) & (a <= 24) & (15 <= b) & (b <= 24)
    tens = (a-15)*10+b-15
    yes = (15 <= c) & (c <= 24) & (d == 198)
    return np.where(ok & (c == 198), tens, np.where(ok & yes, tens*10+c-15, -1))


def read(tag, tables):
    opts = {**restrictions(), **controls()}
    with np.load(DATA/f"neutral_{tag}.npz") as f:
        meta = json.loads(f["meta"].item())
        ids, margins, cpu = f["ids"], f["margin"], f["cpu"]
    verify({"meta": meta}, tag)
    assert meta["names"] == list(opts) and set(opts) == set(NAMES)
    assert meta["rows"] == test() and meta["questions"] == development()
    assert len(bytes.fromhex(meta["raw"])) == 32
    assert ids.shape == (262, len(opts), 539, 4) and margins.shape == ids.shape[:-1]
    assert ids.dtype == np.int32 and ids.min() >= 0 and ids.max() < 151936
    assert np.isfinite(margins).all() and margins.min() >= 0
    assert cpu.shape == (15,3) and np.isfinite(cpu).all() and (cpu[:,0] == 6).all()
    other = snapshot("cutset_"+tag)
    assert all(meta[k] == other["meta"][k] for k in ("prefix","source","mean","right"))
    common = 0
    changed = 0
    code = tag[0].upper()
    data = {}
    for j, (k, use) in enumerate(opts.items()):
        if k in other["results"]:
            alt = np.asarray(other["results"][k]["ids"])
            common += len(alt)
            changed += count((alt != ids[0,j]).any(1))
        masked = through_newline(ids[:,j])
        numbers = decode(masked)
        # Cross-check exact success directly on the token IDs.
        goals = np.asarray([(list(label(n*b))+[-1])[:4] for n,b in test()])
        assert np.array_equal(numbers == GOALS, (masked == goals).all(-1))
        mean, values = numbers[0], numbers[1:]
        unchanged = (masked[1:] == masked[1]).all((0,2))
        if k == "constant":
            assert (ids[:,j] == ids[:,j,:1]).all()
        if k == "all":
            assert (ids[:,j] == ids[:1,j]).all()
        data[k] = (int(use.sum()), mean, values, unchanged)
    assert count(data["all"][3]) == 539
    base = data["constant"][2][:,0]
    tables["checks"].append([code, common, changed, int(cpu[:,0].sum()), int(cpu[:,1].sum()),
                             f"{cpu[:,2].max():.6f}", count(margins == 0),
                             count(base == (M*D).ravel())])
    return data


def resampler():
    groups = np.unique(N)
    rng = np.random.default_rng(813636)
    w = rng.multinomial(len(groups), [1/len(groups)]*len(groups), size=10000)
    relation = (groups[:,None] == N).astype("f8")
    denom = w @ relation.sum(1)

    def paired(z):
        assert z.shape == N.shape and np.isfinite(z).all()
        limits = np.quantile((w @ (relation @ z))/denom, [.025, .975])
        return [fmt(100*p) for p in (z.mean(), *limits)]
    return paired


def evaluate(tag, data, tables, paired):
    from chain import PROMPTS
    code = tag[0].upper()
    # After seeing a zero minimum on the new layout, check the same
    # 258 backgrounds in both layouts without the repeated examples.
    shown={tuple(map(int,t.split("=")[0].split("*"))) for t in PROMPTS["new"].splitlines()}
    demo=np.array([tuple(item) in shown for item in development()])
    assert count(demo)==3 and not shown.intersection(map(tuple,test()))
    out = {}
    success = {}
    for k, name in NAMES.items():
        width, mean, numbers, unchanged = data[k]
        hit = success[k] = numbers == GOALS
        totals = hit.sum(1)
        minidx, maxidx = int(totals.argmin()), int(totals.argmax())
        both = hit.all(0)
        onmean = mean == GOALS
        assert (unchanged | ~both).all()
        print(code, k, count(onmean), totals.min(), fmt(totals.mean()), totals.max(),
              count(both), count(unchanged), flush=True)
        tables["scores"].append([code, name, width, count(onmean), fmt(totals.mean()),
                                 int(totals.min()), int(totals.max()), count(hit.any(0)),
                                 count(both), count(unchanged), count(both & ~onmean)])
        example = lambda i: f"{int(M[i,0])} x {int(D[i,0])}"
        tables["background"].append([code, name, example(minidx), example(maxidx),
                                     *paired(hit.mean(0)-onmean), *paired(both.astype(int)-onmean)])
        summary = dict(correct=count(onmean), fixed=count(unchanged),
                       across=count(both), total=count(hit), by_background=totals.tolist(),
                       by_request=hit.sum(0).tolist())
        kept=totals[~demo]
        matches_demo=(numbers[demo]==(M*D)[demo]).sum(1)
        row=[fmt(kept.mean()),int(kept.min()),int(kept.max()),count(hit[~demo].all(0)),
             *[int(z) for q in zip(totals[demo],matches_demo,strict=True) for z in q]]
        tables["repeated"].append([code,name,*row])
        summary["repeat_check"]=row
        routes = summary["outputs"] = {}
        matches = numbers == PRODUCTS
        for title, subset in (("Four distinct", SEPARATE), ("Different units", STRICT)):
            counts = [count(h & subset) for h in matches]
            remainder = count(subset) - sum(counts)
            assert remainder >= 0
            routes[title] = [*counts,remainder]
            tables["choices"].append([code, name, title, count(subset), *counts, remainder])
        split = summary["strata"] = {}
        for name2, subset in [("Equal multiplier", D == B), ("Equal units", M%10 == N%10),
                              ("Both", (D == B) & (M%10 == N%10)), ("Neither", (D!=B) & (M%10!=N%10)),
                              ("Old one", (D == 1) & (B != 1)), ("New one", (D != 1) & (B == 1)),
                              ("Both larger", (D!=B) & (D>1) & (B>1))]:
            split[name2] = [count(subset & hit), count(subset)]
        tables["strata"].append([code, name, *[f"{a}/{s}" for a,s in split.values()]])
        out[k] = summary
    for a,b in COMPARE:
        x,y = success[a], success[b]
        tables["paired"].append([code, NAMES[a], NAMES[b], count(x & ~y), count(y & ~x),
                                 *paired(x.mean(0)-y.mean(0)),
                                 *paired(x.all(0).astype(int)-y.all(0))])
    return out


def main(partial):
    targets = [list(label(n))+[-1]*(4-len(label(n))) for n in range(10, 892)]
    assert np.array_equal(decode(np.array(targets)),np.arange(10,892))
    assert (decode(np.array([[15,17,20,198],[17,19,22,4],[19,27,198,198]])) == -1).all()
    tables = defaultdict(list)
    out = {"questions": development(), "rows": test()}
    paired = resampler()
    for tag in ("original","new"):
        if partial and not (DATA/f"neutral_{tag}.npz").is_file():
            continue
        out[tag] = evaluate(tag, read(tag,tables), tables, paired)
    if not partial:
        for key, body in tables.items():
            table("neutral_"+key, body)
        (HERE/"neutral_results.json").write_text(json.dumps(out, separators=(",",":"))+"\n")


if __name__ == "__main__":
    main("--partial" in sys.argv)
