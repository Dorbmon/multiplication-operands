"""The original, fixed channel identities, with layer-matched alternatives."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT.parent/"digit_rule"))
from edits import SEEDS, standard
from factors import BACKGROUNDS, PROMPTS, SITES, TRAIN, Rule, grid, name
from transport_plan import prior_masks


def select(key):
    model = Rule(name(key, "original", "small"))
    rank = model.selection()
    masks = {}
    for n in (8, 32, 128, 512, 2048):
        members = [model.block(int(j)) for j in rank[:n]]
        masks[str(n)] = {i: sorted(c for j, c in members if j == i) for i in model.blocks}
    masks["all"] = {i: None for i in model.blocks}
    old = prior_masks(key)
    assert all(masks["128"][i] == old[i]["selected"] for i in old)
    for label in ("variance", "shared", "selected_only", "variance_only"):
        masks[label] = {i: g[label] for i, g in old.items()}
    base = standard(key)
    for j in range(len(SEEDS)):
        label = "random"+str(j)
        masks[label] = {i: sorted(v[label]) for i, v in base.items()}
        assert all(len(masks[label][i]) == len(masks["128"][i]) for i in old)
    return masks


def coordinates(chosen):
    return np.array([(i, c) for i, cols in chosen.items() for c in cols], dtype=np.int64)


def save(tag, arrays, records):
    p = DATA/(tag+".npz")
    tmp = DATA/(tag+"_tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(p)
    p = DATA/(tag+".json.gz")
    tmp = p.with_suffix(".part")
    tmp.write_bytes(gzip.compress(json.dumps(records, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
    tmp.replace(p)


def read(tag):
    with gzip.open(DATA/(tag+".json.gz")) as stream:
        return json.load(stream)
