"""Reparse all new generations, verify counterfactuals, build manuscript tables."""

import json, re, sys
from pathlib import Path
from math import prod
from collections import Counter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "scripts"))


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def value(row):
    if "answer" in row:
        from results import verify_integer

        return verify_integer(row)
    match = re.match(r"^(\d+)(?=\n)", row["text"])
    v = int(match[1]) if match else None
    assert row["value"] == v and 1 <= len(row["ids"]) <= 5
    return v


def check(d):
    op = sum if d["task"] == "add" else prod
    clean = {
        tuple(f): value(row) for f, row in zip(d["facts"], d["clean"], strict=True)
    }
    assert len(clean) == len(d["facts"])
    valid = []
    seen = set()
    assert len(d["sham"]) == len(d["matched"]) == 2 * len(d["cases"])
    for i, case in enumerate(d["cases"]):
        f = case["base"]
        n, b = f
        a, _ = case["local"]
        assert tuple(f) not in seen
        seen.add(tuple(f))
        assert case["local"][1] == b
        donors = case["donors"]
        p = op(donors[0])
        assert p == op(donors[1]) and donors[0][1] != donors[1][1]
        if op == prod:
            scale = 100 if d["task"] == "long" else 10
            u = n % scale
            assert (
                n // scale == a
                and u * b >= scale
                and case["partial"] == scale * p + u * b
            )
            for c, r in donors:
                assert (
                    len(
                        {
                            case["partial"],
                            (scale * c + u) * b,
                            n * r,
                            (scale * c + u) * r,
                            n * b,
                            p,
                            n * b // 100 * 100 + p,
                        }
                    )
                    == 7
                )
        else:
            assert a == n % 10 and case["partial"] == n - a + p
        assert all(case["partial"] != op([n, r]) for c, r in donors)
        ok = all(clean[tuple(x)] == op(x) for x in [f, case["local"], *donors])
        for j in (2 * i, 2 * i + 1):
            assert value(d["sham"][j]) == value(d["matched"][j])
            ok = ok and value(d["matched"][j]) == op(f)
        if ok:
            valid.append(i)
    return valid


def scores(cases, valid, base, local, op=prod):
    assert len(base) == len(local) == 2 * len(cases)
    counts = Counter()
    for i, c in enumerate(cases):
        n, b = c["base"]
        a, _ = c["local"]
        rights = [r for l, r in c["donors"]]
        p = op(c["donors"][0])
        y = list(map(value, base[2 * i : 2 * i + 2]))
        z = list(map(value, local[2 * i : 2 * i + 2]))
        if i not in valid:
            continue
        m = y == [op([n, r]) for r in rights]
        f = z == [op([a, r]) for r in rights]
        t = y == [c["partial"]] * 2
        u = z == [p] * 2
        counts.update(
            dict(M=m, F=f, P=t, U=u, JM=m and f, JP=t and u, K=y == [op([n, b])] * 2)
        )
    return [counts[x] for x in ["M", "P", "F", "U", "JM", "JP", "K"]]


def rows(name, items):
    (ROOT.parent / "tables" / (name + ".tex")).write_text(
        "".join(" & ".join(map(str, row)) + " " + chr(92) * 2 + "\n" for row in items)
    )


def expansion():
    table = []
    for stem, name in [
        ("chat_gemma4", "Gemma 3 4B"),
        ("chat_qwen4", "Qwen3-4B"),
        ("0_mul", "Qwen2.5"),
        ("1_mul", "SmolLM2"),
        ("2_mul", "OLMo 2"),
        ("0_long", "Qwen2.5"),
        ("0_add", "Qwen2.5"),
    ]:
        d = read(stem)
        v = check(d)
        task = {"mul": r"$2\times1$", "long": r"$3\times1$", "add": r"$2+1$"}[d["task"]]
        for site in ["mid", "late"]:
            sc = scores(
                d["cases"],
                v,
                d[site + "_base"],
                d[site + "_local"],
                sum if d["task"] == "add" else prod,
            )
            print(stem, site, len(v), sc)
            table.append([name, task, site, f"{len(v)}/{len(d['cases'])}", *sc[:6]])
    rows("extension", table)


def trace():
    d = read("0_mul")
    r = read("gpu_trace")
    cases = d["cases"]
    valid = [
        i
        for i in check(d)
        if all(
            value(x) == prod(cases[i][f])
            for k, f in enumerate(["base", "local"])
            for x in r["clean"][k][2 * i : 2 * i + 2]
        )
    ]
    for c in cases:
        train = set(map(tuple, r["train"][sum(c["local"]) % 3]))
        assert not train & {tuple(f) for f in [c["local"], *c["donors"]]}
    print(
        "Trace eligibility",
        len(valid),
        "training facts",
        list(map(len, r["train"])),
        "test",
        sum(i >= 40 for i in valid),
    )
    results = []
    for i in range(24):
        y, z = r["scan"][str(i)]
        sc = scores(cases, valid, y, z)
        results.append(sc)
        if i in (11, 15):
            for a, b in zip([y, z], ["base", "local"]):
                ref = d[("mid_" if i == 11 else "late_") + b]
                print(
                    "batch differences",
                    i,
                    b,
                    sum(value(x) != value(t) for x, t in zip(a, ref)),
                )
    for i, row in enumerate(results):
        print(i, row)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chat = read("scan_gemma4")
    cv = check(chat)
    gem = [
        scores(chat["cases"], cv, chat[str(i) + "_base"], chat[str(i) + "_local"])
        for i in range(chat["depth"])
    ]
    print("Gemma", len(cv))
    for i, row in enumerate(gem):
        print("Gemma", i, row)
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.2))
    for row, (series, model, denom) in enumerate(
        [(results, "Qwen2.5-0.5B", len(valid)), (gem, "Gemma 3 4B", len(cv))]
    ):
        for ax, idx, title in zip(
            axes[row], [(0, 1), (2, 3)], ["Embedded", "Isolated"]
        ):
            for j, label, color, marker in zip(
                idx, ["Multiplier", "Product"], "#256d78 #a84c16".split(), "os"
            ):
                ax.plot(
                    range(len(series)),
                    [x[j] for x in series],
                    marker=marker,
                    color=color,
                    label=label,
                    ms=2.8,
                    lw=1.4,
                )
            ax.set(
                title=f"{model} / {title}",
                xticks=[0, 5, 10, 15, 20, 23]
                if not row
                else [0, 5, 10, 15, 20, 25, 30, 33],
                ylim=(-denom * 0.04, denom * 1.06),
            )
            if row:
                ax.set_xlabel("Block index")
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
        axes[row, 0].set_ylabel(f"Hits (of {denom})")
    axes[0, 0].legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout(pad=0.6)
    fig.savefig(ROOT.parent / "figures/depth.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    projection = []
    for i in (11, 15, 16):
        for name in ["factor", "product"]:
            counts = [
                scores(cases, valid, *r["spaces"][f"{i}_{name}_{seed}"])
                for seed in [None, 17, 29, 53]
            ]
            print(i, name, counts)
            projection.append(
                [
                    i,
                    name,
                    *counts[0][:4],
                    max(t[0] for t in counts[1:]),
                    max(t[1] for t in counts[1:]),
                ]
            )
    rows("spaces", projection)

    def effect(arm):
        assert len(arm) == 320
        singles = []
        for j in range(320):
            c = cases[j // 2]
            singles.append(
                j // 2 in valid
                and value(arm[j]) == c["base"][0] * c["donors"][j % 2][1]
            )
        return [
            sum(singles[:80]),
            sum(singles[80:]),
            sum(all(singles[j : j + 2]) for j in range(80, 320, 2)),
        ]

    print("unrestored", effect(r["scan"]["11"][0]))
    assert len(r["restore"]) == 24 and len(r["heads"]) == 14
    for key, arm in r["restore"].items():
        print(key, effect(arm))
    print("selected", r["selected"])
    for key, arm in r["heads"].items():
        print(key, effect(arm))
    rows(
        "components",
        [
            [
                i,
                *effect(r["restore"]["attn" + str(i)])[1:],
                *effect(r["restore"]["mlp" + str(i)])[1:],
            ]
            for i in range(12, 24)
        ],
    )
    rows("heads", [[i, *effect(r["heads"][str(i)])[1:]] for i in range(14)])


def confirm():
    d = read("confirm")
    valid = check(d)
    assert len(valid) == 70

    def paired_hits(arm):
        return {
            i
            for i in valid
            if all(
                value(d["tests"][arm][2 * i + j]) == d["cases"][i]["base"][0] * f[1]
                for j, f in enumerate(d["cases"][i]["donors"])
            )
        }

    full, restored = paired_hits("full"), paired_hits("restore_7")
    assert len(full - restored) == 46 and not restored - full
    pilot = {
        i
        for i, c in enumerate(d["cases"])
        if c["base"][1] == 7 and 31 <= c["base"][0] <= 50
    }
    assert (
        len(set(valid) - pilot) == 64
        and len(full - pilot) == 43
        and len(restored - pilot) == 2
    )
    assert not {tuple(c["base"]) for c in d["cases"]} & {
        tuple(c["base"]) for c in read("0_mul")["cases"]
    }
    out = {}
    for k, arm in d["tests"].items():
        hits = scores(d["cases"], valid, arm, arm)
        out[k] = hits[0]
        print(k, hits[0], hits[6])
    natural = read("natural")
    assert natural["original"] == d["matched"]
    cases = d["cases"]
    nv = [
        i
        for i in valid
        if all(
            value(natural["changed"][2 * i + j]) == cases[i]["base"][0] * f[1]
            for j, f in enumerate(cases[i]["donors"])
        )
    ]
    print("Natural eligibility", len(nv))
    for k, a in natural["swap"].items():
        sc = scores(cases, nv, a, a)
        print(k, sc[0], sc[-1])
    rows(
        "confirm",
        [
            [
                label,
                out["restore_" + k],
                out["insert_" + k],
                out["insert_" + k + "_clean20"],
            ]
            for label, k in [
                ("Head 0", "0"),
                ("Head 7", "7"),
                ("Head 8", "8"),
                ("Heads 7 and 8", "(7, 8)"),
                ("All heads", "None"),
            ]
        ],
    )


if __name__ == "__main__":
    expansion()
    trace()
    confirm()
