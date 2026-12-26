"""Compare NumPy predictions with the corresponding GPU calculation offline."""

import gzip
import json
from itertools import product

import numpy as np
from settings import HERE, ROOT, snapshot, test, trial
from upper_cpu import DIGEST, FOUR, READS, REV

# Name, original GPU arm, label in the table
MATCH = [
    ("all", "full", "All reads"),
    ("four", "r90", "Four reads"),
    ("rest", "r90_rest", "Other 38"),
    ("keys", "r90_k", "Keys only"),
    ("values", "r90_v", "Values only"),
    ("recent", "r90_token", "Last token"),
    ("digit", "r90_digit", "Digit means"),
    ("without_11T", "r90_omit0_11", "Omit T, H11"),
    ("without_10U", "r90_omit1_10", "Omit U, H10"),
    ("without_11U", "r90_omit1_11", "Omit U, H11"),
    ("without_7R", "r90_omit2_7", "Omit R, H7"),
]


def seq(x):
    return tuple(x[: x.index(198) + 1] if 198 in x else x)


def count(x):
    return int(np.count_nonzero(x))


def summarize(rows, ids, record):
    tokens = record["ids"]
    gap = np.asarray(record["gaps"])
    assert np.shape(tokens) == np.shape(ids) == gap.shape == (539, 4)
    assert (
        np.isfinite(gap).all()
        and (gap >= 0).all()
        and (0 <= np.asarray(tokens)).all()
        and (np.asarray(tokens) < 151936).all()
    )
    labels = [
        tuple([15 + int(t) for t in str(left * right)] + [198]) for left, right in rows
    ]
    gpu, cpu = list(map(seq, ids)), list(map(seq, tokens))
    a = np.array([h == t for h, t in zip(gpu, labels)])
    b = np.array([h == t for h, t in zip(cpu, labels)])
    same = np.array([x == y for x, y in zip(cpu, gpu)])
    steps = np.array([[j < len(q) for j in range(4)] for q in cpu])
    # Compare the gap on the first divergent query, when histories are identical.
    wrong = np.flatnonzero(~same)
    first = (np.asarray(tokens)[wrong] != np.asarray(ids)[wrong]).argmax(-1)
    sel = np.zeros_like(steps)
    sel[wrong, first] = True
    assert np.all(~sel | steps)
    covered = (
        np.arange(4)[None, :]
        <= np.where(same, 3, (np.asarray(tokens) != np.asarray(ids)).argmax(-1))[
            :, None
        ]
    ) & steps
    other = covered & ~sel
    bad = [
        {
            "row": rows[i],
            "gpu": gpu[i],
            "cpu": cpu[i],
            "position": int(t),
            "gap": gap[i, t],
        }
        for i, t in zip(wrong, first)
    ]
    return {
        "gpu": count(a),
        "cpu": count(b),
        "gain": count(~a & b),
        "loss": count(a & ~b),
        "both": count(a & b),
        "agree": count(same),
        "shared_error": count(~a & same),
        "differ": bad,
        "gap_diff": float(np.median(gap[sel])) if bad else None,
        "gap_match": float(np.median(gap[other])),
        "steps_match": count(other),
    }


def check(want, gpu, trial_data, name):
    assert gpu["meta"]["revision"] == REV
    assert gpu["test"] == trial_data["rows"] == test()
    assert gpu["selected"]["r90"] == trial_data["reads"] == [[11], [10, 11], [7]]
    chosen = gpu["plans"][name]
    assert set(chosen["inputs"]) == {"16"}
    reads = [
        str(j) + letter for letter, h in zip("TUR", chosen["inputs"]["16"]) for j in h
    ]
    assert set(reads) == set(READS[want])
    assert chosen.get("lookup", "pair") == ("digit" if want == "digit" else "pair")
    assert chosen.get("kind", "kv") == {"keys": "k", "values": "v"}.get(want, "kv")
    assert chosen.get("slots", "history") == (
        "token" if want == "recent" else "history"
    )


def main():
    with gzip.open(ROOT / "calculator/data/compact.json.gz") as f:
        compact = json.load(f)
    original = trial("original")
    new = trial("new")
    assert new["reads"] == original["reads"]
    assert original["meta"]["revision"] == new["meta"]["revision"] == REV
    assert compact["ids"]["r90"] == original["ids"]["all"]
    o = snapshot("upper_numpy")
    assert o["revision"] == REV and o["sha256"] == DIGEST
    assert o["rows"] == test() and o["bs"] == 90
    assert set(o["runs"]) == {"original", "new"}
    assert set(o["runs"]["original"]) == {t[0] for t in MATCH} and set(
        o["runs"]["new"]
    ) == {"four"}
    tables, data = [], {}
    for c, n, _ in MATCH:
        check(c, compact, original, n)
        data[c] = summarize(o["rows"], compact["ids"][n], o["runs"]["original"][c])
    data["new"] = summarize(o["rows"], new["ids"]["all"], o["runs"]["new"]["four"])
    assert FOUR == ("11T", "10U", "11U", "7R")
    for tokens in [
        compact["ids"]["r90_omit2_7"],
        o["runs"]["original"]["without_7R"]["ids"],
    ]:
        groups = {}
        for (left, _), row in zip(o["rows"], tokens):
            groups.setdefault(left, set()).add(seq(row))
        assert len(groups) == 60 and all(len(s) == 1 for s in groups.values())
    for k, _, label in MATCH + [("new", "", "New, four reads")]:
        d = data[k]
        assert d["cpu"] - d["gpu"] == d["gain"] - d["loss"]
        assert d["agree"] == d["shared_error"] + d["both"]
        line = [
            label,
            *[d[k] for k in ("gpu", "cpu", "agree", "shared_error", "gain", "loss")],
        ]
        line += [
            "--" if d[k] is None else f"{d[k]:.3f}" for k in ("gap_diff", "gap_match")
        ]
        tables.append(" & ".join(map(str, line)) + r" \\")
        print(*line)
    (ROOT / "tables" / "upper_numpy.tex").write_text("\n".join(tables) + "\n")
    for prompt in ("original", "new"):
        ex = o["example"][prompt]
        assert set(ex) == {"".join(k) for k in product("36", repeat=4)}
        for b in ("3", "6"):
            idx = o["rows"].index([34, int(b)])
            assert ex[b * 4] == o["runs"][prompt]["four"]["ids"][idx]
        for t in range(1, 4):
            for key, row in ex.items():
                assert row[:t] == ex[key[:t] + "6" * (4 - t)][:t]
        print(
            prompt,
            {
                k: "".join(str(j - 15) if 15 <= j <= 24 else f"<{j}>" for j in seq(v))
                for k, v in ex.items()
            },
        )
    data["example"] = o["example"]
    (HERE / "upper_summary.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
