"""Table bodies for the reduced-circuit study."""
from plan_compact import ROOT, SITES, PROMPTS, BACKGROUNDS, name

LABELS = dict(full="Reduced", left="Left", right="Right", h0="First head", h1="Second head",
              bias="Reference", skip="Skip", noskip="No input skip", cut="Cut first",
              cut_all="Cut all", first="First MLP", last="Last MLP", both="First and last",
              both_cut="Both, cut", relay="Relay", strict="Two, relay", strict_cut="Two, relay, cut",
              shared="Shared", selected_only="S only", tangent="Tangent", add="Add",
              joint="Joint", module_read="Module", module_live="Module, live",
              reduced_read="Reduced, vocab", reduced_live="Reduced, live")
LABELS.update({"omit"+str(i): "Omit M"+str(i) for i in range(15, 21)})
LABELS.update({"factor"+format(i, "03b"): "Flags "+format(i, "03b") for i in range(8)})


def save(stem, rows):
    p = ROOT.parent / "tables" / ("compact_"+stem+".tex")
    p.write_text("".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows))


def render(data):
    verify, geom, comparisons, sizes = [], [], [], []
    for key in SITES:
        model = "2.5" if key == "q25" else "3.5"
        group = [data[name(key, f, b)] for f in PROMPTS for b in BACKGROUNDS]
        rows = []
        for code, label in LABELS.items():
            if code not in group[0]["outcomes"]:
                continue
            a = [v["outcomes"][code] for v in group]
            rows.append([label]+[x[h] for x in a for h in ("hit", "match", "agree", "short")])
        assert len(rows) == len(group[0]["outcomes"])
        save(key, rows)
        for fmt in PROMPTS:
            for bg in BACKGROUNDS:
                row = [model, "F" if fmt == "fresh" else "O", "24" if bg == "small" else "86"]
                record = data[name(key, fmt, bg)]
                stats = record["outcomes"]
                precision = record["errors"]
                verify.append(row+[f"{precision[k]*1e13:.2f}" for k in ("channels", "residual", "scores")]+
                             [f"{record['drift']*1e5:.2f}"]+[stats[k]["match"] for k in
                              ("reduced_read", "module_read", "reduced_live", "module_live")])
                for k, label in (("continuous", "Full"), ("module", "Module"), ("rounding", "Rounding")):
                    m = record["channels"][k]["all"]
                    geom.append(row+[label]+[f"{m[a][z]:.3f}" for a in ("raw", "mixed")
                                            for z in ("fit", "score", "cosine", "ratio")])
                comparisons.append(row+[stats[k][v] for k in ("full", "add", "cut", "strict", "joint")
                                         for v in ("both", "tied")])
                sizes.append(row+[record["sizes"][k]["hit"] for k in ("8", "32", "128", "512", "2048",
                    "all", "variance", "shared", "selected_only", "variance_only",
                    *["random"+str(i) for i in range(5)])])
    save("checks", verify)
    save("channels", geom)
    save("pairs", comparisons)
    save("sizes", sizes)
