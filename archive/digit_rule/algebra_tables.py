"""Tables for the registered fits to the separated channel responses."""
from factors import ROOT, SITES, PROMPTS, BACKGROUNDS, name

LABELS = dict(none="Zero", exact="Measured", product1="Product 1", product2="Product 2",
              product4="Product 4", product6="Product 6", product8="Product 8",
              tensor2="Tensor 2", tensor4="Tensor 4", distinct="Unequal powers", left1="Left 1",
              left2="Left 2", left4="Left 4", tens="Tens", units="Units",
              separate="Both terms", carry="Carry", tens_carry="Tens and carry", sum="Sum",
              reverse="Reversed", hundreds="Hundreds bin", leading="First digit",
              harmonic2="Harmonics 2", harmonic4="Harmonics 4")
LABELS.update({"rank"+str(i): "Rank "+str(i) for i in range(1, 9)})
LABELS.update({"right"+str(i): "Right "+str(i) for i in (1, 2, 4)})


def write(stem, body):
    p = ROOT.parent / "tables" / ("algebra_" + stem + ".tex")
    p.write_text("".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in body))


def render(report):
    titles = dict(q25="2.5", q35s="3.5")
    def formatted(n):
        return f"{n:.2f}"

    compressed = []
    for model in SITES:
        joint = []
        source = report[name(model, "original", "small")]["fits"]
        assert set(source) == set(LABELS)
        for code, label in LABELS.items():
            d = source[code]
            if code.startswith("right") or code.startswith("rank"):
                compressed.append([titles[model], label] +
                         [formatted(d["grid"][c]) for c in ("channels", "scores")])
            if code.startswith("right"):
                continue
            row = [label, d.get("rank", "--")]
            for s in ("training", "all", "long", "same"):
                row += [formatted(d[s][k]) for k in ("channels", "scores")]
            row += [d["hits"], d["agreement"], d["short"]]
            row += [formatted(d["actual"][v]["actual"]) for v in ("original", "fresh", "times")]
            joint.append(row)
        write(model, joint)
    across = []
    noise = []
    for model in SITES:
        for ex in PROMPTS:
            for bg in BACKGROUNDS:
                group = [titles[model], "O" if ex == "original" else "F", "24" if bg == "small" else "86"]
                t = report[name(model, ex, bg)]
                row = group[:]
                for code in ("product4", "harmonic2", "tensor4", "rank4"):
                    d = t["fits"][code]
                    row += [formatted(d["long"][z]) for z in ("channels", "scores")]
                    row += [d["hits"]]
                across.append(row)
                r = t["null"]
                assert r["n"] == 128
                vals = []
                for i in range(3):
                    vals += [formatted(r[k][i]) for k in ("min", "median", "max")]
                    vals += [r["at_least"][i]]
                noise.append(group + vals)
    write("compressed", compressed)
    write("other", across)
    write("permuted", noise)
