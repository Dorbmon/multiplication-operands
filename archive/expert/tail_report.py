"""Audit Qwen4 suffixes, keeping every prompt and every requested digit."""
import json
import sys

import numpy as np

from joint_report import count, sampling
from mixed_plan import assignments
from plan import DATA, ROOT, PROMPTS, grid, table
from tail_plan import ARMS, trials

PANELS = {"all": "All", "possible": "Possible", "short": "Short only", "never": "Neither",
          "never7": "Neither 1--7", "different": "Distinct", "old": "Old", "stable": "Stable"}
NAMES = {"old": "Text", "x": "X", "v": "V", "both": "Both"}


def read(tag):
    rows, columns, levels = trials()
    assert ARMS == ("old", "x", "v", "both")
    obs = table("tail_"+tag)
    joint = table("joint_"+tag)
    assert (obs["meta"] == joint["meta"] and obs["tag"] == tag and obs["prefix"] == PROMPTS[tag]
            and obs["index"] == joint["index"] == rows.tolist() and obs["bs"] == 80
            and obs["columns"] == columns.tolist() and obs["levels"] == levels.tolist()
            and obs["branches"] == list(ARMS))
    bs = obs["bs"]*obs["window"]
    assert len(obs["groups"]) == (len(columns)+bs-1)//bs
    for k, batch in enumerate(obs["groups"]):
        length = min(bs, len(columns)-k*bs)
        assert np.shape(batch["ids"]) == (4, length, 4)
        assert np.shape(batch["scores"]) == (4, length, 3, 10)
    ids, z = [np.concatenate([v[name] for v in obs["groups"]], axis=1) for name in ("ids", "scores")]
    assert np.isfinite(z).all() and np.min(ids) >= 0
    d = np.asarray(obs["meta"]["digits"])
    nl, = obs["meta"]["nl"]
    assert d.shape == (10,) and len(set(d)) == 10 and nl not in d
    numeric = np.isin(ids[..., 1:], d)
    assert np.array_equal(d[z.argmax(-1)[numeric]], ids[..., 1:][numeric])
    # Text and the two singly edited networks start from the ACTUAL joint winner.
    first = np.asarray(joint["results"]["ids"])[levels, levels, columns]
    assert np.all(first == ids[..., 0])
    blank = levels == 0
    assert np.all(ids[:, blank] == ids[0, blank]) and np.all(z[:, blank] == z[0, blank])
    assert np.array_equal(columns[blank], np.arange(len(rows)))
    same = first == first[blank][columns]
    assert np.array_equal(ids[0, same], ids[0, blank][columns[same]])
    assert np.array_equal(z[0, same], z[0, blank][columns[same]])
    # For any fixed input the observed text alone must determine the same answer.
    seen = {}
    for i, key in enumerate(zip(columns, first)):
        j = seen.setdefault(key, i)
        assert np.array_equal(ids[0, i], ids[0, j]) and np.array_equal(z[0, i], z[0, j])
    seq = np.full_like(ids, -2)
    seq[ids == nl] = -1
    for k, token in enumerate(d):
        seq[ids == token] = k
    return seq, z, ids, nl, earlier(obs, joint, columns, levels)


def earlier(obs, joint, c, g):
    """How often did extending the history alter the old equals prediction?"""
    a, b = np.asarray([[0, 0], [1, 0], [0, 1], [1, 1]]).T
    previous, scores = [np.array(joint["results"][k])[a[:, None]*g, b[:, None]*g, c]
                        for k in ("ids", "scores")]
    diagnostics = []
    stable = np.ones(len(g), dtype=bool)
    for j in range(4):
        groups = [batch["checks"][j] for batch in obs["groups"]]

        def field(name, key=None):
            return np.concatenate([np.asarray(v[name] if key is None else v[name][key]).reshape(4, -1)
                                  for v in groups], axis=1)

        pred = field("first")
        raw = field("scores").reshape(4, len(g), 10)
        assert pred.shape == previous.shape and np.isfinite(raw).all()
        assert np.isfinite(pred).all() and np.min(pred) >= 0
        digit = np.asarray(joint["meta"]["digits"])
        numeric = np.isin(pred, digit)
        assert np.array_equal(digit[raw.argmax(-1)[numeric]], pred[numeric])
        r = dict(total=pred.size, changed=count(pred != previous), score=count((raw != scores).any(-1)),
                 maximum=float(np.max(abs(raw-scores))))
        for label, w in (("x", 512), ("v", 4096)):
            change, peak = field(label, "changed"), field(label, "maximum")
            assert change.shape == peak.shape == pred.shape
            assert np.min(change) >= 0 and np.max(change) <= w and np.isfinite(peak).all()
            assert np.array_equal(change > 0, peak > 0)
            r[label] = dict(changed=count(change), maximum=float(peak.max()))
        if j == 0:
            assert r["changed"] == r["score"] == r["x"]["changed"] == r["v"]["changed"] == 0
        # At a *fixed length*, all future continuations for the same
        # unedited input must reproduce the same earlier prediction and
        # earlier scores, even when the supplied first digit changes.
        assert np.array_equal(pred[0], pred[0, :398][c])
        assert np.array_equal(raw[0], raw[0, :398][c])
        for label in ("x", "v"):
            for measure in ("changed", "maximum"):
                value = field(label, measure)
                # Both measured before replacement and before any changed
                # signal could flow to that position in a causal decoder.
                assert np.all(value == value[0, :398][c])
        stable &= (pred == previous).all(0)
        diagnostics.append(r)
    return diagnostics, stable


def equality(a, b, nl):
    """Raw token equality, ignoring anything AFTER the first terminating newline."""
    mismatch = a != b
    stopped = (a == nl) | (b == nl)
    before = np.concatenate([np.ones(a.shape[:-1]+(1,), bool), ~np.maximum.accumulate(stopped, -1)[..., :-1]], axis=-1)
    diff = mismatch & before
    return ~diff.any(-1), np.where(diff.any(-1), diff.argmax(-1), 4)


def metrics(seq, n, product):
    d0, d1, d2, d3 = np.moveaxis(seq, -1, 0)
    two = (d0 > 0) & (d1 >= 0) & (d2 == -1)
    three = (d0 > 0) & (d1 >= 0) & (d2 >= 0) & (d3 == -1)
    number = np.where(three, 100*d0+10*d1+d2, np.where(two, 10*d0+d1, -1))
    legal = (number % n == 0) & (number >= n) & (number <= 9*n)
    return dict(two=two, three=three, valid=legal, changed=legal & (number != product),
                suffix=three & (number % 100 == product % 100), intact=number == product,
                valid_move=legal & ((number % 100 != product % 100) | two))


def collect(tag):
    seq, z, raw, nl, (checks, stable) = read(tag)
    rows, c, f, g, never = assignments()
    k = len(rows)
    n0, b0 = np.array(grid())[rows].T
    native = metrics(seq[0, :k], n0, n0*b0)
    assert np.array_equal(seq[0, :k, 0], n0*b0//100)
    n, b = n0[c], b0[c]
    actual = seq[0, k:, 0]
    hit = actual == g
    p = n*b
    assert np.array_equal(f, p//100)
    m = metrics(seq[:, k:], n, p)
    products = n[:, None]*np.arange(1, 10)
    reach = products//100 == g[:, None]
    possible = reach.any(1)
    short = ~possible & ~never
    assert count(possible) == 1598 and count(short) == 370
    # Diagnostic after specifying the primary panels. No valid answer with
    # that hundreds digit can be obtained by retaining the original suffix.
    different = possible & ~(reach & (products % 100 == p[:, None] % 100)).any(1)
    assert not m["valid"][:, hit & never].any()
    assert not (m["valid"][:, hit & different] & m["suffix"][:, hit & different]).any()
    raw, z = raw[:, k:], z[:, k:]
    exact, split = equality(raw, raw[-1], nl)
    assert np.all(split > 0)
    # At the second token histories agree even on a failed first-digit request.
    delta = z[:, :, 0]-z[-1, :, 0]
    spread = (np.square(delta-delta.mean(-1, keepdims=True)).mean(-1))**.5
    out = dict(checks=checks, ordinary={name: count(x) for name, x in native.items()}, panels={})
    panels = dict(all=np.ones(len(c), bool), possible=possible, short=short, never=never,
                  never7=never & (g != 8) & (f != 8), different=different, old=actual == f, stable=stable[k:])
    for key, mask in panels.items():
        report = sampling(n[mask])
        rec = out["panels"][key] = dict(n=count(mask), hit=count(hit & mask),
                    left=len(set(n[mask])), old=count(mask & (actual == f)), arms={})
        for i, arm in enumerate(ARMS):
            r = rec["arms"][arm] = {label: {name: count(x[i] & select) for name, x in m.items()}
                        for label, select in (("any", mask), ("success", mask & hit))}
            r["split"] = np.bincount(split[i, mask], minlength=5)[1:].tolist()
            r["equal"] = count(exact[i] & mask)
            r["hit_equal"] = count(exact[i] & mask & hit)
            r["raw_equal"] = count((raw[i] == raw[-1]).all(1) & mask)
            r["difference"] = report(100.*(~exact[i, mask]))
            r["rmse"] = report(spread[i, mask])
            for name in ("suffix", "valid", "valid_move"):
                a, w = m[name][-1], m[name][i]
                r[name] = dict(gain=count(a & ~w & mask), loss=count(~a & w & mask),
                               points=report((100.*(1.*a-w))[mask]))
        print(tag, key, rec["n"], rec["hit"], rec["old"],
              rec["arms"]["both"]["any"], rec["arms"]["both"]["success"],
              [rec["arms"][t]["split"] for t in ARMS[:3]])
    return out


def save(name, lines):
    (ROOT.parent/"tables"/("tail_"+name+".tex")).write_text(
        "".join(" & ".join(map(str, r))+r" \\"+"\n" for r in lines))


def render(data):
    scores, contrast, precision = [], [], []
    for tag, obj in data.items():
        letter = "O" if tag == "original" else "F"
        for length, d in enumerate(obj["checks"]):
            precision.append([letter, length, d["total"], d["changed"], d["score"], f'{d["maximum"]:.2f}',
                              *[t for k in ("x", "v") for t in (d[k]["changed"], f'{d[k]["maximum"]:.3f}')]])
        for panel, p in obj["panels"].items():
            r = p["arms"]["both"]
            scores.append([letter, PANELS[panel], p["n"], p["hit"], p["old"],
                           *[r["any"][k] for k in ("two", "three", "suffix", "valid", "changed", "valid_move")],
                           *[r["success"][k] for k in ("suffix", "valid", "valid_move")],
                           p["arms"]["old"]["hit_equal"]])
            if panel not in ("all", "possible", "never", "old", "stable"):
                continue
            for arm in ARMS[:-1]:
                a = p["arms"][arm]
                contrast.append([letter, PANELS[panel], NAMES[arm], *a["split"],
                                 *[f"{x:.1f}" for x in a["difference"]], f'{a["rmse"][0]:.3f}',
                                 *[a["any"][k] for k in ("suffix", "valid")],
                                 a["suffix"]["gain"], a["suffix"]["loss"],
                                 *[f"{x:.1f}" for x in a["suffix"]["points"]]])
    save("precision", precision)
    save("scores", scores)
    save("contrast", contrast)


def main():
    out = {}
    for tag in PROMPTS:
        if "--partial" in sys.argv and not (DATA/("tail_"+tag+".json.gz")).is_file():
            continue
        out[tag] = collect(tag)
    if len(out) == len(PROMPTS):
        render(out)
    (ROOT/"tail_results.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
