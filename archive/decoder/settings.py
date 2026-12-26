"""Protocol for the compressed free decoder. No model library is needed to score runs."""
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"
BUDGETS = (16, 32, 64, 128, 256, 512)
MAIN = 128
RIDGE = 0.001
RANDOM = (51929, 283, 7128)
METHODS = ("pivot", "variance", "norm", "random0", "random1", "random2")
LEVELS = tuple(range(16, 24))
TAGS = ("original", "new")
HEADS = {18: (12,), 19: (3,), 22: (0, 3, 4, 6)}
ACTIVE = [[i, h] for i, heads in HEADS.items() for h in heads]
DEMO = {"original": ((23, 4), (67, 5)), "new": ((87, 3), (21, 4), (58, 6))}


def trial(tag):
    with gzip.open(ROOT / "calculator" / "data" / ("pruned_"+tag+".json.gz")) as f:
        src = json.load(f)
    assert src["bs"] == 200 and src["reads"] == [[11], [10, 11], [7]]
    assert src["plans"]["constant"] == {"mode": "average", "heads": ACTIVE}
    assert src["prefix"] == "".join(f"{n}*{b}={n*b}\n" for n, b in DEMO[tag])
    assert src["rows"] == test()
    return src


def development():
    return [[n, b] for n in range(10, 100) for b in range(1, 10)
            if n//10 in (2, 5, 8) and n != 23]


def test():
    return [[n, b] for n in range(10, 100) for b in range(1, 10)
            if n//10 not in (2, 5, 8) and (n, b) != (67, 5)]


def grid():
    return [[n, b] for n in range(10, 100) for b in range(1, 10)]


def snapshot(key):
    with gzip.open(DATA / (key+".json.gz")) as f:
        return json.load(f)


def write(key, data):
    target = DATA / (key+".json.gz")
    tmp = target.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(data, allow_nan=False, separators=(",", ":")).encode(),
                                  compresslevel=5, mtime=0))
    tmp.replace(target)
