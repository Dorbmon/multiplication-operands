"""Visual key for the in-model path cuts. Run after inside_report.py."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from inside_plan import SITES, design

HERE = Path(__file__).resolve().parent
INK, SEA, FIRE, COOL = "#122b42", "#006e65", "#aa4128", "#406797"
GRAY, MIST, SURF = "#516574", "#e5edf2", "#dfefeb"
mpl.rcParams.update({"font.size": 8.4, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "text.color": INK, "lines.solid_capstyle": "round"})


def main():
    with (HERE / "inside_results.json").open() as f:
        data = json.load(f)
    native, transfer = [data["q25_original_"+k] for k in ("native", "transfer")]
    assert native["checked"] and transfer["checked"]
    masks, rules = design("q25")
    assert SITES["q25"] == (16, 20, 7, 8)
    counts = {i: len(cols) for i, cols in masks["128"].items()}
    assert all(rules["both"]["columns"][str(i)] == "none" for i in (17, 18, 19))
    assert sum(counts.values()) == 128
    fig, ax = plt.subplots(figsize=(7.2, 4.03))
    ax.set_position([0, 0, 1, 1])
    ax.set(xlim=(0, 720), ylim=(403, 0))
    ax.axis("off")

    def label(x, y, s, color=INK, bold=False, size=8.4, ha="center"):
        ax.text(x, y, s, ha=ha, va="center", color=color,
                weight="bold" if bold else "normal", size=size)

    def line(x, y, u, v, color=GRAY, arrow=True, width=1.1):
        if arrow:
            ax.add_patch(FancyArrowPatch((x, y), (u, v), arrowstyle="-|>", color=color,
                         lw=width, mutation_scale=9, shrinkA=0, shrinkB=0))
        else:
            ax.plot([x, u], [y, v], color=color, lw=width)

    def box(x, w, head, body, color=INK, face=MIST):
        ax.add_patch(FancyBboxPatch((x-w/2, 83), w, 50, boxstyle="round,pad=0,rounding_size=4",
                                    lw=0, facecolor=face))
        label(x, 99, head, color=color, bold=True)
        label(x, 117, body, color=color, size=8.05)

    label(2, 10, "(a)  Which changes reach M20?", bold=True, ha="left", size=9.4)
    label(718, 10, "Qwen2.5-0.5B  ·  equals sign", ha="right", color=GRAY)
    box(54, 104, "H7 + H8", "read from R", SEA, SURF)
    box(193, 108, "M16", f'{counts[16]} channels')
    box(358, 128, "M17 to M19", f'{sum(counts[i] for i in (17, 18, 19))} channels')
    box(523, 108, "M20", f'{counts[20]} channels')
    box(664, 108, "Upper layers", "first digit", SEA, SURF)
    # The two terms tested at M20 are differences of MLP writes. Show the
    # shortcut explicitly. The earlier writes still travel along the skip.
    line(106, 108, 138, 108)
    line(247, 108, 293, 108)
    line(422, 108, 468, 108, COOL, width=1.45)
    line(577, 108, 609, 108)
    line(193, 82, 193, 57, FIRE, False, 1.4)
    line(193, 57, 523, 57, FIRE, False, 1.4)
    line(523, 57, 523, 82, FIRE, width=1.4)
    label(358, 41, "M16 write into M20", FIRE, True)
    for x in (54, 193, 358):
        line(x, 134, x, 159, GRAY, False, .9)
        ax.plot([x], [159], "o", color=GRAY, ms=2.6)
    line(54, 159, 664, 159, GRAY, False, .9)
    line(664, 159, 664, 134, GRAY, width=.9)
    label(358, 177, "The residual skip still carries the earlier writes.", GRAY)
    line(2, 197, 718, 197, "#bccbd4", False, .65)
    label(2, 217, "(b)  Correct first digits", bold=True, ha="left", size=9.4)
    for x, heading, panel in ((252, "Restoring the digit", native), (496, "Changing the digit", transfer)):
        label(x, 217, heading + f'  ({panel["size"]:,})', ha="left", bold=True)
    rows = (("base", "Baseline"), ("changed", "All responses"),
            ("sparse", "128 channels"), ("cut_first", "Cut M16 into M20"),
            ("cut_all", "Cut M16–19 into M20"), ("both", "Keep only M16 and M20"),
            ("hold", "Hold the 128 fixed"))
    for j, (k, title) in enumerate(rows):
        y = 246+23*j
        color = {"sparse": SEA, "cut_first": FIRE, "cut_all": COOL}.get(k, GRAY)
        label(2, y, title, color, k == "sparse", ha="left")
        for x, panel in ((252, native), (496, transfer)):
            n = panel["active"]["outcomes"][k]["hit"]
            ax.barh(y, 165, left=x, height=9.5, color="#e9eff2")
            ax.barh(y, n/panel["size"]*165, left=x, height=9.5, color=color)
            label(x+216, y, f"{n:,}", color, k == "sparse", ha="right")
    fig.savefig(HERE.parent / "figures" / "through_m20.pdf", bbox_inches="tight", pad_inches=.012,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
