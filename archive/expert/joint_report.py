"""Agreement, disagreement and score additivity of the two late messages."""
import json
import sys

import numpy as np

from joint_plan import DIGITS, design, means
from plan import DATA, ROOT, PROMPTS, grid, table


def count(x):
    return int(np.count_nonzero(x))


def sampling(n):
    left, labels = np.unique(n, return_inverse=True)
    weights = np.random.default_rng(1038).multinomial(len(left), np.ones(len(left))/len(left), 10000)
    denominator = weights@np.bincount(labels)
    assert (denominator > 0).all()

    def report(v):
        assert v.shape == n.shape and np.isfinite(v).all()
        samples = (weights@np.bincount(labels, weights=v))/denominator
        return [float(v.mean()), *np.quantile(samples, [.025, .975]).tolist()]
    return report


def scores(n, f, g, y, z):
    """Each row denotes one recipient and requested digit. f and g are arrays."""
    assert n.shape == f.shape == g.shape
    r = np.arange(len(n))
    report = sampling(n)

    def gap(w):
        return w[r, g]-w[r, f]
    t = z[g, g, r]
    joint = y[g, g, r] == g
    out = dict(n=len(n), left=len(set(n)), joint=count(joint), old=count(y[g, g, r] == f),
               gap=report(gap(t)))
    for k, j in (("ordinary", np.zeros_like(f)), ("anchored", f)):
        base, expert, value = z[j, j, r], z[g, j, r], z[j, g, r]
        pred = expert+value-base
        h = y[g, j, r] == g
        v = y[j, g, r] == g
        err = pred-t
        move = t-base
        center = lambda w: w-w.mean(1, keepdims=True)
        residual = center(err)
        sc = out[k] = dict(expert=count(h), value=count(v), baseline=count(y[j, j, r] == g),
                           both_alone=count(h & v), either=count(h | v), neither_joint=count(~(h | v) & joint),
                           gains=count(joint & ~h), losses=count(h & ~joint),
                           hit_change=report((joint.astype(float)-h)*100),
                           margin_base=report(gap(base)), margin_e=report(gap(expert)),
                           margin_v=report(gap(value)), margin_add=report(gap(pred)),
                           interaction=report(-gap(err)), above=count(gap(err) < 0),
                           joint_digit=count(t.argmax(1) == g),
                           additive=count(pred.argmax(1) == g), agreement=count(pred.argmax(1) == t.argmax(1)),
                           extra=report((1.*(t.argmax(1) == g)-(pred.argmax(1) == g))*100),
                           fit=float(1.-np.square(residual).sum()/np.square(center(move)).sum()))
        assert sc["gains"]-sc["losses"] == out["joint"]-sc["expert"]
        assert abs(sc["interaction"][0]-(out["gap"][0]-sc["margin_add"][0])) < 1.e-8
    # For a single target, V can be replaced by each of six disagreeing
    # alternatives. Keep all of them. Average before bootstrapping.
    q = np.array([[i for i in DIGITS if i not in (a, b)] for a, b in zip(f, g)])
    assert q.shape == (len(g), 6)
    y1 = y[g[:, None], q, r[:, None]]
    e = y1 == g[:, None]
    hits = count(e)
    v = count(y1 == q)
    old = count(y1 == f[:, None])
    out["conflict"] = dict(n=y1.size, expert=hits, value=v, old=old, other=int(y1.size-hits-v-old),
                           change=report((joint-e.mean(1))*100))
    return out


def audit(tag):
    rows, dev, support = design()
    obj = table("joint_"+tag)
    source = table(tag)
    levels = list(range(9))
    assert source["prefix"] == PROMPTS[tag]
    assert obj["meta"] == source["meta"] and obj["index"] == rows.tolist() and obj["source"] == tag
    assert obj["levels"] == levels and obj["dev"] == dev.tolist() and obj["support"] == support.tolist()
    assert obj["bs"] == 80 and obj["window"] == 12
    raw = np.array(obj["results"]["ids"])
    z = np.array(obj["results"]["scores"], dtype=float)
    assert raw.shape == (9, 9, 398) and z.shape == raw.shape+(10,) and np.isfinite(z).all()
    digits = np.array(obj["meta"]["digits"])
    y = z.argmax(-1)
    numeric = np.isin(raw, digits)
    assert np.array_equal(digits[y[numeric]], raw[numeric])
    y[~numeric] = -1
    n, b = np.asarray(grid())[rows].T
    f = n*b//100
    assert np.array_equal(raw[0, 0], np.asarray(source["obs"]["native"])[rows])
    assert np.array_equal(z[0, 0], np.asarray(source["obs"]["digits"])[rows])
    assert np.array_equal(y[0, 0], f)
    r = np.arange(len(rows))
    own = dict(expert=count(y[f, 0, r] == f), value=count(y[0, f, r] == f), joint=count(y[f, f, r] == f))
    j, k = np.nonzero(np.arange(1, 9)[:, None] != f)
    g = j+1
    reachable = np.any(n[k, None]*np.arange(1, 10)//100 == g[:, None], axis=1)
    assert len(k) == 2786 and reachable.sum() == 1598 and (~reachable).sum() == 1188
    # Stronger exploratory restriction after seeing the original answers.
    # A requested digit must be impossible even as the first of *two* digits.
    products = n[k, None]*np.arange(1, 10)
    first = np.where(products < 100, products//10, products//100)
    never = np.all(first != g[:, None], axis=1)
    assert never.sum() == 818 and not np.any(never & reachable)
    panels = dict(all=np.ones(len(k), bool), possible=reachable, impossible=~reachable,
                  never=never, never7=never & (g != 8) & (f[k] != 8),
                  nosingle=(g != 8) & (f[k] != 8))
    for i in DIGITS:
        panels["to"+str(i)] = g == i
    out = dict(unchanged=own, nonnumeric=count(~numeric), panels={})
    for panel, cond in panels.items():
        p = k[cond]
        out["panels"][panel] = scores(n[p], f[p], g[cond], y[:, :, p], z[:, :, p])
    return out


def save(file, rows):
    (ROOT.parent/"tables"/("assign_"+file+".tex")).write_text(
        "".join(" & ".join(map(str, r))+r" \\"+"\n" for r in rows))


def render(data):
    outcomes, interaction, details = [], [], []
    for tag, d in data.items():
        letter = "O" if tag == "original" else "F"
        for panel, p in d["panels"].items():
            title = dict(all="All", possible="Possible", impossible="Impossible", nosingle="No 8", never="Neither", never7="Neither 1--7").get(panel, panel[2:])
            a, b, c = p["ordinary"], p["anchored"], p["conflict"]
            if panel.startswith("to"):
                details.append([letter, title, p["n"], a["expert"], a["value"], p["joint"], p["old"],
                                a["neither_joint"], a["additive"], a["agreement"],
                                *[f"{q:.2f}" for q in a["interaction"]]])
                continue
            outcomes.append([letter, title, p["n"], a["expert"], a["value"], p["joint"], p["old"],
                             a["neither_joint"], b["expert"], b["value"], c["expert"], c["value"],
                             c["old"], c["other"], *[f"{q:.1f}" for q in c["change"]]])
            for m, rec in (("Live", a), ("Means", b)):
                interaction.append([letter, title, m, p["n"], rec["joint_digit"], rec["additive"], rec["agreement"],
                                    f'{rec["fit"]:.2f}', *[f"{q:.2f}" for q in
                                     (rec["margin_base"][0], rec["margin_e"][0], rec["margin_v"][0],
                                      rec["margin_add"][0], p["gap"][0], *rec["interaction"])]])
    save("outcomes", outcomes)
    save("interaction", interaction)
    save("digits", details)


def main(partial):
    a, b = means()
    assert a.shape == (8, 512) and b.shape == (8, 4096)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    data = {}
    for tag in PROMPTS:
        if partial and not (DATA/("joint_"+tag+".json.gz")).is_file():
            continue
        data[tag] = audit(tag)
        for k in ("all", "impossible", "never", "never7", "nosingle"):
            p = data[tag]["panels"][k]
            print(tag, k, p["n"], p["ordinary"]["expert"], p["ordinary"]["value"],
                  p["joint"], p["ordinary"]["additive"], p["ordinary"]["interaction"], p["conflict"])
    if not partial:
        render(data)
    (ROOT/"joint_results.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main("--partial" in sys.argv)
