"""Offline audit of individual interventions on all 4,864 channels of M22."""
import base64
import json
import sys

import numpy as np

from report import TEST, TARGET, TWO, estimates, number, labels, alphabet, hit, save
from settings import DATA, HERE, TAGS, development, test, snapshot

WIDTH = 4864
CHANNEL = 3533
SITES = ("four", "three", "rest", "all", "keys", "values", "kv")
TITLES = ("Four", "Three", "Other ten", "All heads", "Key", "Value", "Key and value")
ARMS = ("", "_restore", "_all", "_other", "_take")
ACTIONS = ("Off", "Restore 3533", "Restore all", "Other channels", "Take 3533")
RANK = {"restore": ("four", "four_all", "four_restore"),
        "take": ("native", "take_all", "four_take"),
        "mean": ("native", "mean_all", "mean")}
TRUTH = labels(TARGET)


def join(parts, name, field):
    return np.concatenate([np.asarray(p["branches"][name][field]) for p in parts])


def metrics(outputs, target):
    """Whole answers are scored through the terminator, ignoring later steps."""
    a = outputs[:, 0] == TRUTH[:, 0]
    b = a & (outputs[:, 1] == TRUTH[:, 1])
    ok = hit(outputs)
    effect = estimates(ok.astype(int)-hit(target))
    return dict(first=number(a), both=number(b), short=number(TWO & ok), long=number(~TWO & ok),
                first3=number(~TWO & a), both3=number(~TWO & b), correct=number(ok),
                changed=number(a & (outputs[:, 1] != target[:, 1])), **effect)


def decode(ids, count):
    b = base64.b64decode(ids.encode("ascii"), validate=True)
    a = np.frombuffer(b, dtype="<i4").reshape(WIDTH+3, count)
    assert a.min() >= 0 and a.max() < 151936
    return a


def check_rank(parts, one, live, ids):
    raw = [p["ranks"][one] for p in parts]
    names = RANK[one]
    checks = {}
    z = np.hstack([decode(q["ids"], 77) for q in raw])
    assert np.array_equal(z[2], z[3+CHANNEL])
    for j, name in enumerate(names):
        mismatches = z[j] != ids[name][:, 1]
        for x, obs in zip(np.split(mismatches, len(raw)), raw):
            assert number(x) == obs["checks"][name]["changed"]
        checks[name] = dict(count=number(mismatches), inputs=TEST[mismatches].tolist(),
                            worst=max(v["checks"][name]["error"] for v in raw))
    active = live[:, 0] == TRUTH[:, 0]
    target = TRUTH[:, 1]+15
    # All products have at least two digits, so target is always a digit here.
    assert target.min() >= 15 and target.max() <= 24
    y = z[3:]
    ok = active & (y == target)
    base = active & (z[0] == target)
    summary = {
        "both": ok.sum(1), "switch": (active & (y != z[0])).sum(1),
        "gain": (ok & ~base).sum(1), "loss": (~ok & base).sum(1),
        "long": (ok & ~TWO).sum(1), "short": (ok & TWO).sum(1)
    }
    higher = one == "restore"
    score = summary["both"]
    direction = score if higher else -score
    assert np.all(score == summary["long"]+summary["short"])
    assert np.all(score == number(base)+summary["gain"]-summary["loss"])
    order = np.argsort(-direction, kind="stable")
    runner = order[order != CHANNEL][0]
    best = np.flatnonzero(direction == direction.max())
    loc = ({"best": best.tolist(), "channel": int(CHANNEL), "score": int(score[CHANNEL]),
            "rank": 1+number(direction > direction[CHANNEL]),
            "ties": number(direction == direction[CHANNEL]), "other": int(runner),
            "alt": int(score[runner]), "max_other_change": int(np.delete(summary["switch"], CHANNEL).max()),
            "switch": int(summary["switch"][CHANNEL]), "correct_before": number(base),
            "correct_all": number(active & (z[1] == target)),
            "counts": {k: v.tolist() for k, v in summary.items()},
            "controls": checks, "nondigit": number((y < 15) | (y > 24))})
    # For each row the same first digit was used in all 4,864 interventions.
    # Compare with holding the baseline fixed under the sweep's batch layout.
    loc["difference"] = estimates(ok[CHANNEL].astype(int)-base)
    loc["runner_difference"] = estimates(ok[CHANNEL].astype(int)-ok[runner])
    return loc


def evaluate(tag):
    obj = snapshot("intact_"+tag)
    prev = snapshot("reference_"+tag)
    assert obj["meta"] == prev["meta"] and obj["prefix"] == prev["prefix"]
    assert obj["channel"] == CHANNEL and obj["bs"] == 77 and obj["width"] == 16
    assert obj["rows"] == test() and obj["dev"] == development() and obj["tag"] == tag
    assert obj["heads"] == {"four": [0, 3, 4, 6], "three": [0, 4, 6],
        "rest": [1, 2, 5, 7, 8, 9, 10, 11, 12, 13], "all": list(range(14))}
    parts = obj["groups"]
    assert len(parts) == 7
    planned = {"native", "identity", "mean", "mean_all", "take_all"}
    planned.update(k+v for k in SITES for v in ARMS)
    for p in parts:
        assert set(p["branches"]) == planned and set(p["ranks"]) == set(RANK)
        assert p["branches"]["native"] == p["branches"]["identity"]
    raw = {name: join(parts, name, "ids") for name in sorted(planned)}
    y = {name: alphabet(a) for name, a in raw.items()}
    live = y["native"]
    z = {}
    out = {}
    for k, seq in y.items():
        a = join(parts, k, "logits")
        z[k] = join(parts, k, "z")
        assert seq.shape == (539, 4) and np.array_equal(live[:, 0], seq[:, 0])
        assert a.shape == (539, 10) and z[k].shape == (539,) and np.isfinite(a).all() and np.isfinite(z[k]).all()
        digits = (seq[:, 1] >= 0) & (seq[:, 1] < 10)
        assert np.array_equal(seq[digits, 1], a[digits].argmax(1))
        target = "native"
        for site in SITES:
            if k in [site+q for q in ("_restore", "_all", "_other")]:
                target = site
        out[k] = metrics(seq, y[target])
    for p in SITES:
        for k in ("_restore", "_all"):
            assert np.array_equal(z[p+k], z["native"])
        for k in ("_take", "_other"):
            assert np.array_equal(z[p+k], z[p])
    assert np.unique(z["mean"]).size == 1 and np.array_equal(z["mean"], z["mean_all"])
    assert np.array_equal(z["four"], z["take_all"])
    ranks = {k: check_rank(parts, k, live, raw) for k in RANK}
    extended = snapshot("finish_"+tag)
    primary = ranks["restore"]
    assert extended["tag"] == tag and extended["meta"] == obj["meta"]
    assert extended["targets"] == [CHANNEL, primary["other"], -3, -2]
    assert extended["bs"] == obj["bs"] and extended["width"] == obj["width"]
    full = np.array(extended["ids"])
    assert full.shape == (7, 4, 77, 4)
    final = np.concatenate(list(full), axis=1)
    candidates = [decode(p["ranks"]["restore"]["ids"], 77) for p in parts]
    board = np.hstack(candidates)
    completion = []
    for i, channel in enumerate(extended["targets"]):
        assert np.array_equal(final[i, :, 0], raw["native"][:, 0])
        assert np.array_equal(final[i, :, 1], board[channel+3])
        score = metrics(alphabet(final[i]), y["four"])
        upper = {-3: primary["correct_before"], -2: primary["correct_all"]}
        assert score["both"] == upper.get(channel, primary["counts"]["both"][channel])
        assert score["correct"] <= score["both"]
        completion.append(score)
    certified = completion[0]["correct"] > primary["alt"]
    print(tag, "whole", *[q["correct"] for q in completion],
          "upper limit on all others", primary["alt"], "first", certified)
    for k, r in ranks.items():
        print(tag, k, r["correct_before"], r["score"], r["rank"], r["ties"], r["other"], r["alt"],
              "switches", r["switch"], r["max_other_change"],
              "mismatch", [x["count"] for x in r["controls"].values()], flush=True)
    print(tag, {k: [out[k+t]["correct"] for t in ARMS] for k in SITES}, flush=True)
    return dict(branch=out, ranks=ranks, completion=completion, first=certified)


def render(data):
    changes = [(k, label) for k, label in (("native", "Original"), ("mean", "Mean 3533"),
               ("mean_all", "Mean M22"), ("take_all", "Take M22"))]
    rows = []
    for k, title in zip(SITES, TITLES):
        changes.extend((k+a, title if not a else r"\quad "+name) for a, name in zip(ARMS, ACTIONS))
    for k, label in changes:
        info = [data[t]["branch"][k] for t in TAGS]
        rows.append([label, *[v[x] for v in info for x in
                             ("both", "both3", "short", "long", "correct", "gain", "loss")]])
    save("intact", rows)
    order = []
    effects = []
    for t in TAGS:
        s = data[t]
        sample = "O" if t == "original" else "N"
        for k, r in s["ranks"].items():
            order.append([sample, k, r["correct_before"], r["correct_all"], r["score"],
                          r["rank"], r["ties"], r["other"], r["alt"], r["switch"], r["max_other_change"],
                          *[a["count"] for a in r["controls"].values()]])
        for k, title in zip(SITES, TITLES):
            for row, key in [(title, k), (r"\quad Restore", k+"_restore"), (r"\quad Take", k+"_take")]:
                m = s["branch"][key]
                effects.append([sample, row, m["changed"], m["gain"], m["loss"],
                                *[f"{v:.1f}" for v in (m["avg"], *m["interval"])]])
    save("intact_ranks", order)
    save("intact_effects", effects)


def main():
    data = {}
    for t in TAGS:
        if "--partial" in sys.argv and not (DATA/("intact_"+t+".json.gz")).is_file():
            continue
        data[t] = evaluate(t)
    if len(data) == len(TAGS):
        render(data)
    (HERE/"intact_results.json").write_text(json.dumps(data, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
