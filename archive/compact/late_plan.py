"""Rank and control definitions for the upper MLPs. No model import."""
import numpy as np

SIZES = (8, 16, 32, 64, 128, 256, 512, 1024, 2048)
SEEDS = (5931, 1951, 2314, 38, 9990)
PRIMARY = 256


def select_channels(site, scores):
    """Apply each ranking globally. Match layer counts to the primary mask for controls."""
    layers = sorted(int(i) for i in scores)
    assert layers == list(range(site+1, 24))
    counts = [len(scores[str(i)]["sensitivity"]) for i in layers]
    assert len(set(counts)) == 1
    width = counts[0]
    index = np.arange(len(layers)*width)
    metrics = {}
    for col in ("sensitivity", "variance", "direct"):
        x = np.array([scores[str(i)][col] for i in layers])
        assert x.shape == (len(layers), width) and np.isfinite(x).all() and x.min() >= 0
        metrics[col] = np.lexsort((index, -x.ravel()))

    def split(top):
        return {i: sorted(int(j % width) for j in top if j // width == r) for r, i in enumerate(layers)}

    plans = {str(n): split(metrics["sensitivity"][:n]) for n in SIZES}
    primary = plans[str(PRIMARY)]
    for col in ("direct", "variance"):
        plans[col] = split(metrics[col][:PRIMARY])
    plans["matched"] = {}
    for j, i in enumerate(layers):
        ranked = metrics["variance"]
        plans["matched"][i] = sorted((ranked[ranked//width == j][:len(primary[i])] % width).tolist())
    for j, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        plans["random"+str(j)] = {i: sorted(rng.choice(width, size=len(primary[i]), replace=False).tolist())
                                  for i in layers}
    for q, m in plans.items():
        assert sum(map(len, m.values())) == (int(q) if q.isdigit() else PRIMARY)
    plans["all"] = {i: None for i in layers}
    for name, src in (("without", primary), ("without_random", plans["random0"])):
        plans[name] = {i: sorted(set(range(width))-set(cols)) for i, cols in src.items()}
    return plans
