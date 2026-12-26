"""Rebuild the paper's numeric tables and matched-case figure from the saved generations."""
from collections import defaultdict
import gzip
import json
from hashlib import sha256
from itertools import product
import re
from statistics import mean
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = (ROOT / "data/protocol.json").read_bytes()
PANEL = json.loads(PROTOCOL)["panel"]
RUNS = json.loads(gzip.decompress((ROOT / "data/observations.json.gz").read_bytes()))
NAMES = dict(qwen35_4="Qwen3.5-4B", qwen35_9="Qwen3.5-9B", gemma4_12="Gemma 4 12B",
             qwen4="Qwen3-4B", gemma4="Gemma 3 4B", gemma12="Gemma 3 12B")
ARMS = ("mid_span", "late_span", "early_rhs", "unit_mid", "unit_late",
        "zero_mid", "mid_rhs_only", "mid_after_rhs")


def verify_integer(output):
    text = output["text"].lstrip()
    match = re.match(r"[0-9]+", text)
    value = None
    if match:
        tail = text[match.end():].lstrip(" \t")
        if not tail or tail == ".":
            terminated = output["eos"]
        else:
            terminated = re.match(r"(?:\r?\n|[。；;!?！？]|[.,](?![0-9]))", tail)
        if terminated:
            value = int(match.group())
    assert value == output["answer"], output
    return value


def audit_ablation():
    archive = json.loads(gzip.decompress((ROOT / "data/ablation.json.gz").read_bytes()))
    for key, number in [("unit_4b", 8), ("unit_12b", 0)]:
        rows = archive[key]
        assert len(rows) == 16 and sum(r["passed"] for r in rows) == number
    anchor = next(r for r in archive["unit_4b"] if r["fact"] == "4×8=")
    assert (anchor["answer"], anchor["diagonal_drop"], anchor["worst_unrelated"]["drop"]) == (40, 51, 7.25)
    for contrast, n, effect, probability in [("A", 40, 5.9453125, .0546875),
                                             ("B", 42, 10.6064453125, .00390625)]:
        source_means = []
        count = 0
        for run in archive["paired_4b"].values():
            differences = []
            for pair in run["pairs"]:
                if pair["contrast"] != contrast or not pair["eligible"]:
                    continue
                drops = []
                for key in ("target_prompt", "control_prompt"):
                    prompt = pair[key]
                    idx = -1 - pair["place"]
                    drops.append(run["clean"][prompt]["margins"][idx]
                                 - run["treatment"][prompt]["margins"][idx])
                differences.append(drops[0] - drops[1])
                assert differences[-1] == pair["diff"]
            source_means.append(mean(differences))
            count += len(differences)
        assert count == n and len(source_means) == 8 and mean(source_means) == effect
        scores = [mean(x * s for x, s in zip(source_means, signs))
                  for signs in product((-1, 1), repeat=len(source_means))]
        assert sum(score >= effect for score in scores) / len(scores) == probability


def write_rows(name, rows):
    lines = [" & ".join(map(str, row)) + r" \\" for row in rows]
    (ROOT / "tables" / (name + ".tex")).write_text("\n".join(lines) + "\n")


def paired(arm, case, rows):
    a, b = case["local"]
    n = case["base"][0]
    unit = arm.startswith("unit")
    expected_donors = [case["local"]] if arm == "zero_mid" else case["donors"]
    assert [row["donor"] for row in rows] == expected_donors
    labels = []
    for row in rows:
        c, d = row["donor"]
        assert row["condition"] == arm
        assert row["recipient"] == (case["local"] if unit else case["base"])
        value = verify_integer(row["output"])
        if arm == "zero_mid":
            expected = {"unchanged": n*b}
        elif unit:
            expected = {"donor": c*d, "unchanged": a*b, "factor": a*d}
        else:
            u = n % 10
            expected = {"partial": 10*c*d+u*b, "left": (10*c+u)*b, "right": n*d,
                        "both": (10*c+u)*d, "unchanged": n*b, "donor": c*d,
                        "write_suffix": 100*(n*b//100)+c*d}
        assert len(set(expected.values())) == len(expected)
        assert all(expected[k] == v for k, v in row["expected"].items())
        labels.append(next((k for k, v in expected.items() if v == value),
                           "invalid" if value is None else "other"))
    return labels[0] if len(set(labels)) == 1 else "mixed"


def analyze(run):
    assert sha256(PROTOCOL).hexdigest() == run["environment"]["protocol_sha256"]
    clean = {tuple(row["fact"]): verify_integer(row["output"]) for row in run["clean"]}
    assert len(clean) == len(run["clean"]) == 56
    results = {}
    for case in PANEL:
        facts = [case["base"], case["local"], *case["donors"]]
        valid = all(clean[tuple(f)] == f[0]*f[1] for f in facts)
        results[case["id"]] = {"valid": valid}
    for arm in ARMS:
        groups = defaultdict(list)
        for row in run[arm]:
            assert results[row["case"]]["valid"] == row["eligible"]
            groups[row["case"]].append(row)
        for case in PANEL:
            rows = groups[case["id"]]
            label = paired(arm, case, rows)
            if arm == "zero_mid":
                assert rows[0]["output"]["answer"] == clean[tuple(case["base"])]
            results[case["id"]][arm] = label
    return results


def show_cases(results):
    order = sorted(PANEL, key=lambda p: (p["predictions"][0]["donor"], p["id"]))
    fig, ax = plt.subplots(figsize=(6.9, 2.75))
    colors = {"unit": "#256d78", "both": "#a84c16", "neither": "#edf0f1", "excluded": "white"}
    for y, key in enumerate(NAMES):
        for x, case in enumerate(order):
            r = results[key][case["id"]]
            state = "neither"
            if not r["valid"]:
                state = "excluded"
            elif r["late_span"] == "partial":
                assert r["unit_late"] == "donor"
                state = "both"
            elif r["unit_late"] == "donor":
                state = "unit"
            ax.add_patch(Rectangle((x+.06, y+.08), .88, .84, facecolor=colors[state],
                                   edgecolor="#819199" if state=="excluded" else "none",
                                   hatch="//" if state=="excluded" else None, linewidth=.5))
    for x in (4, 8, 12, 16):
        ax.axvline(x, color="#9eaaaf", lw=.6)
    ax.set(xlim=(0,20), ylim=(6,0))
    ax.set_yticks([n+.5 for n in range(6)], NAMES.values(), fontsize=9)
    ax.set_xticks([2,6,10,14,18], ["12","16","18","24","36"], fontsize=10)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Product shared by both donors", fontsize=10, labelpad=6)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [Patch(facecolor=colors[k], hatch="//" if k=="excluded" else None,
                     edgecolor="#819199" if k=="excluded" else "none", label=label)
               for k,label in [("unit","Isolated only"),("both","Isolated and embedded"),
                               ("neither","Neither"),("excluded","Baseline error")]]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.47, -.04), ncol=4,
              frameon=False, fontsize=8.7, columnspacing=1.15, handlelength=1.2)
    fig.tight_layout(pad=.35)
    fig.savefig(ROOT / "figures/embedding.pdf", bbox_inches="tight",
                metadata={"Creator":"Matplotlib","CreationDate":None})
    plt.close(fig)


def robustness(results):
    """Exploratory checks on the fixed panel, preserving the two-donor unit."""
    products, carry = {}, set()
    for case in PANEL:
        i = case["id"]
        n, b = case["base"]
        assert case["local"] == [n // 10, b]
        (c, d), (e, f) = case["donors"]
        assert c*d == e*f and d != f
        products[i] = c*d
        prefix = 10*c*d + (n*b) % 10
        if (n % 10)*b >= 10:
            carry.add(i)
        for prediction in case["predictions"]:
            assert (prediction["partial"] != prefix) == (i in carry)
    assert len(products) == 20 and len(carry) == 19
    matched, outcomes = [], []
    for key, rows in results.items():
        valid = {i for i in rows if rows[i]["valid"]}
        def hits(arm, label):
            return {i for i in valid if rows[i][arm] == label}
        def joint(depth, isolated, embedded):
            return hits("unit_" + depth, isolated) & hits(depth + "_span", embedded)
        middle = joint("mid", "factor", "right")
        later = joint("late", "donor", "partial")
        calibrated = hits("unit_late", "donor") & carry
        # Omit all recipients sharing a donor product together.
        rates = []
        for product_value in set(products.values()):
            keep = {i for i in valid if products[i] != product_value}
            rates.append(len(middle & keep) / len(keep))
        matched.append([NAMES[key], len(valid), len(middle), len(joint("mid", "donor", "partial")),
                        len(joint("late", "factor", "right")), len(later),
                        f"{len(later & carry)}/{len(calibrated)}" if calibrated else "--"])
        print(key, "middle joint multiplier range omitting one product:", min(rates), max(rates))
        for depth in ("mid", "late"):
            counts = [len(hits(depth + "_span", label)) for label in
                      ("partial", "left", "right", "both", "unchanged", "donor", "write_suffix")]
            outcomes.append([NAMES[key], depth, *counts, len(valid) - sum(counts)])
    write_rows("matched", matched)
    write_rows("outcomes", outcomes)


def main():
    audit_ablation()
    results = {k: analyze(RUNS[k]) for k in NAMES}
    common = set.intersection(*({i for i,r in rows.items() if r["valid"]} for rows in results.values()))
    mid, site, late, sensitivity, panel = [], [], [], [], []
    for key, rows in results.items():
        cases = [r for r in rows.values() if r["valid"]]
        count = lambda arm, outcome: sum(r[arm] == outcome for r in cases)
        n = len(cases)
        env = RUNS[key]["environment"]
        mid.append([NAMES[key], n, count("mid_span","right"), count("mid_span","partial"),
                    count("unit_mid","factor")])
        site.append([NAMES[key], n, count("early_rhs","right"),count("mid_rhs_only","right"),
                     count("mid_after_rhs","unchanged")])
        local = count("unit_late","donor")
        joint = sum(r["unit_late"] == "donor" and r["late_span"] == "partial" for r in cases)
        late.append([NAMES[key], f"{env['mid']} / {env['late']}", n, local, count("late_span","partial"),
                     f"{joint}/{local}" if local else "--"])
        sensitivity.append([NAMES[key], len(common),
                            sum(rows[i]["mid_span"]=="right" for i in common),
                            sum(rows[i]["mid_span"]=="partial" for i in common),
                            sum(rows[i]["late_span"]=="partial" for i in common)])
    for case in sorted(PANEL,key=lambda c:(c["predictions"][0]["donor"],c["id"])):
        times = lambda f: rf"${f[0]}\times {f[1]}$"
        p,q=case["predictions"]
        panel.append([times(case["base"]), *[times(d) for d in case["donors"]], p["partial"],
                      f"{p['right']}, {q['right']}"])
    for name, table in [("middle",mid),("position",site),("late",late),("sensitivity",sensitivity),("panel",panel)]:
        write_rows(name,table)
    def eligible_outputs(key, arm):
        return [r for r in RUNS[key][arm] if r["eligible"]]

    middle_outputs = [r for key in NAMES for r in eligible_outputs(key, "mid_span")]
    assert len(middle_outputs) == 236
    assert all(r["output"]["answer"] != r["expected"]["partial"] for r in middle_outputs)
    assert sum(r["output"]["answer"] == r["expected"]["partial"]
               for r in eligible_outputs("qwen35_9", "late_span")) == 5
    assert sum(r["output"]["answer"] is not None and r["output"]["answer"] not in r["expected"].values()
               for r in eligible_outputs("gemma12", "late_span")) == 28
    robustness(results)
    show_cases(results)
    print("Verified 20 cases, 6 checkpoints, 336 baselines and",
          sum(len(run[a]) for run in RUNS.values() for a in ARMS), "intervention outputs.")


if __name__ == "__main__":
    main()
