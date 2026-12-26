"""Audit the source controls and the analytic reconstruction of a lag at A38."""
import json
import sys

import numpy as np

from lag_plan import arguments, bank, interventions
from measure import count, rows
from plan import DATA, ROOT, PROMPTS, grid, pairs, table
from rec_report import score


def assess(tag):
    z = table("lag_"+tag)
    prior = table("delta_"+tag)
    source = table(tag)
    assert z["source"] == tag and z["meta"] == prior["meta"] == source["meta"]
    assert z["bs"] == prior["bs"] and z["index"] == pairs().tolist()
    a, b = interventions(prior["rank"]["order"])
    assert a == z["interventions"] and b == z["crossed"] and z["matches"] == arguments()
    assert all(len(v) == 19 for v in bank())
    full = z["comparison"]
    matched = z["sources"]
    m = np.asarray(arguments())
    take = m[:, 0]
    for k in ("ids", "scores"):
        for label in ("same", "full", "native_lag", "swap_lag"):
            assert full[k][label] == prior["test"][k][label]
        for x, y in (("same", "same"), ("full", "full"), ("lag", "swap_lag")):
            assert np.array_equal(matched[k][x], np.array(full[k][y])[take])
    standard = score(pairs(), full, source, a)
    aux = score(pairs()[take], matched, source, b)
    assert standard["eligible"] == 1318 and aux["eligible"] == 762
    obs = dict(full=standard, matched=aux)
    e = {k: np.asarray(v) for k, v in z["errors"].items()}
    assert all(v.shape == (1318,) and (v >= 0).all() and np.isfinite(v).all() for v in e.values())
    def ratio(x, y):
        return float(np.sqrt(e[x].sum()/e[y].sum()))
    errors = obs["numerics"] = {"conv": ratio("conv_error", "conv")}
    for scheme in ("native", "explicit"):
        errors[scheme+"_base"] = ratio(scheme+"_base_error", "base")
        for term, ref, target in (("total", "swap_lag", "lag"), ("value", "v", "value")):
            key = scheme+"_"+term
            diff = np.array(full["scores"][key]) - np.array(full["scores"][ref])
            agreements = np.array(full["ids"][key]) == np.array(full["ids"][ref])
            errors[key] = dict(relative=ratio(key+"_error", target+"_changed"),
                               agree=count(agreements), rms=float(np.mean(diff**2)**.5),
                               maximum=float(abs(diff).max()))
    facts = np.array(grid())
    labels = facts.prod(1)//100
    ids = np.array(source["meta"]["digits"])[labels]
    ok = ids == np.array(source["obs"]["native"])
    ref, goal = pairs()[take].T
    assert np.array_equal(ids[m[:, 1]], ids[m[:, 2]])
    assert np.all(ids[m[:, 1]] != ids[ref]) and np.all(ids[m[:, 1]] != ids[goal])
    clean = np.all(ok[m[:, 1:]], axis=1) & ok[ref] & ok[goal]
    exclude = [grid().index(x) for x in ((25, 7), (82, 4))]
    novel = ~np.isin(m[:, 1:], exclude).any(1)
    assert count(novel) == 756 and np.array_equal(novel[::2], novel[1::2])
    assert np.array_equal(clean[::2], clean[1::2])
    obs["sensitivity"] = {}
    for name, valid in (("all", np.ones(len(ref), dtype=bool)), ("clean", clean),
                        ("no_demo", novel), ("both", clean & novel)):
        panel = obs["sensitivity"][name] = dict(n=count(valid), arms={}, contrasts={})
        target = ids[goal]
        hits = {}
        for k, v in matched["ids"].items():
            pred = np.array(v)
            hit = hits[k] = pred == target
            panel["arms"][k] = dict(single=count(valid & hit),
                 both=count(valid[::2] & hit[::2] & hit[1::2]),
                 common_digit=count(valid & (pred == ids[m[:, 1]])))
        unique, inv = np.unique(facts[ref[valid], 0], return_inverse=True)
        size = len(unique)
        panel["left"] = size
        weights = np.random.default_rng(1778).multinomial(size, np.ones(size)/size, 10000)
        denom = weights @ np.bincount(inv)

        def margin(key):
            scores = np.array(matched["scores"][key])
            ix = np.arange(len(ref))
            return scores[ix, labels[goal]] - scores[ix, labels[ref]]

        for k, j in [("md", "pb"), ("md", "mb"), ("pd", "pb"), ("md", "pd"), ("mb", "pb"),
                     ("base_md", "base_pb"), ("v_md", "v_pb"), ("qk_md", "qk_pb"),
                     ("two_md", "two_pb")]:
            v = (hits[k].astype(int) - hits[j].astype(int))[valid]
            change = (margin(k)-margin(j))[valid]

            def spread(x):
                est = weights @ np.bincount(inv, weights=x) / denom
                return np.quantile(est, [.025, .975]).tolist()
            panel["contrasts"][k+"-"+j] = dict(gain=count(v > 0), loss=count(v < 0),
                    diff=float(v.mean()), ci=spread(v), logits=float(change.mean()), logit_ci=spread(change))
    return obs


def render(out):
    def fixed(x):
        return f"{x:.2f}"
    def emit(which, title, codes):
        lines = []
        for k, label in codes.items():
            row = [label]
            for t in out.values():
                r = t[which]["arms"][k]
                row.extend([r[c] for c in ("way", "both", "gain", "loss")])
                row.extend([fixed(r["margin"]), *map(fixed, r["ci"])])
            lines.append(row)
        assert set(codes) == set(t[which]["arms"])
        rows("lag_"+title, lines)

    labels = dict(same="Original", full="Exchange", native_lag="Lag only", swap_lag="Both")
    for k in ("q", "k", "v", "qk", "qv", "kv"):
        labels[k] = k.upper()
    for n in (1, 2, 4, 8):
        for k, tag in [("keep", "First"), ("omit", "Omit"), ("v", "V")]:
            labels[k+str(n)] = tag + " " + str(n)
    for mode, i in (("native", "N"), ("explicit", "X")):
        for part, text in (("total", "both"), ("memory", "memory"), ("local", "local"), ("value", "V")):
            labels[mode+"_"+part] = i + " " + text
    labels.update(mean_b="Mean $b$", mean_d="Mean $d$", base_mean_b="Base mean $b$", base_mean_d="Base mean $d$")
    emit("full", "full", labels)
    labels = dict(same="Original", full="Exchange", lag="Both")
    for code, tag in [("", ""), ("base_", "Base "), ("v_", "V "), ("qk_", "QK "), ("two_", "Two ")]:
        for src in (("md", "pb") if code else ("md", "pb", "mb", "pd")):
            labels[code+src] = tag+"$"+src+"$"
    emit("matched", "donors", labels)
    lines = []
    for name, v in out.items():
        letter = "O" if name == "original" else "F"
        for k, u in v["sensitivity"].items():
            for key, d in u["contrasts"].items():
                if k != "all" and key != "md-pb":
                    continue
                h, j = key.split("-")
                stem = {"all": "All", "clean": "Correct", "no_demo": "New", "both": "Both"}[k]
                desc = key.replace("_", " ").replace("-", " vs. ")
                row = [letter, stem, desc, u["n"], u["left"]]
                for x in (h, j):
                    row.append(u["arms"][x]["single"])
                row += [d["gain"], d["loss"], *[f"{s*100:.1f}" for s in d["ci"]]]
                row += [fixed(d["logits"]), *map(fixed, d["logit_ci"])]
                lines.append(row)
    rows("lag_cross", lines)
    lines = []
    for mode in ("native", "explicit"):
        for term in ("total", "value"):
            row = [mode.title(), term.title()]
            for t in out.values():
                a = t["numerics"][mode+"_"+term]
                row += [f"{a['relative']:.4f}", a["agree"], f"{a['rms']:.4f}", fixed(a["maximum"])]
            lines.append(row)
    rows("lag_checks", lines)


def main(partial):
    out = {}
    for p in PROMPTS:
        if partial and not (DATA/("lag_"+p+".json.gz")).exists():
            continue
        r = out[p] = assess(p)
        for section in ("full", "matched"):
            print(p, section, {k: x["way"] for k, x in r[section]["arms"].items()})
        print("accuracy", r["numerics"])
        print("cross", r["sensitivity"]["all"]["contrasts"]["md-pb"])
    if len(out) == 2:
        render(out)
    (ROOT/"lag_results.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main("--partial" in sys.argv)
