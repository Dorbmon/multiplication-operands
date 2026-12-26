"""Check the values, score exact outputs and compare all symbol relabelings."""
from functools import lru_cache
from itertools import chain, permutations
import gzip
import json
import math
import sys

import numpy as np

from notation_plan import (MODELS, SOURCES, SETS, BANKS, TIMES, DATA, ROOT, arms,
                           cases, development, proposed)
from checkpoints import MODELS as IDENTITIES, PREFIX

LABEL = dict(ascii="Digits", full="Full width", han="Chinese", formal="Financial",
             word="English", letter="Letters")
MODEL = dict(q25="2.5", q35s="3.5")


def bfloat(x):
    # Match CPU fp64 -> fp32 -> bf16 in the inference script.
    y = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    z = (y + 0x7fff + ((y >> 16) & 1)) & 0xffff0000
    return z.view(np.float32)


@lru_cache
def labels():
    rows = np.fromiter(chain.from_iterable(permutations(range(9))),
                       dtype=np.uint8, count=9*math.factorial(9))
    return rows.reshape(-1, 9)


def scores_for_labels(y, left, target):
    full = left != 67
    assert full.sum() == 531 and np.array_equal(target[full], np.tile(np.arange(1, 10), 59))
    valid = (full & (y % left == 0) & (y >= left) & (y <= left*9))
    matrix = np.zeros((9, 9), dtype=np.int16)
    np.add.at(matrix, (target[valid]-1, (y//left)[valid]-1), 1)
    scores = sum(matrix[i, a] for i, a in enumerate(labels().T))
    assert scores[0] == matrix.trace() == ((y == left*target) & full).sum()
    assert abs(scores.mean()-valid.sum()/9) < 1.e-9
    return dict(matrix=matrix.tolist(), matched=int(scores[0]), maximum=int(scores.max()),
                mean=float(scores.mean()), ties=int((scores == scores[0]).sum()),
                exceed_or_equal=int((scores >= scores[0]).sum()))


def verify(obj, key):
    i, heads = MODELS[key]
    assert obj["key"] == key and obj["site"] == i and obj["heads"] == heads
    assert obj["kv"] == {"q25": 1, "q35s": 0}[key]
    assert obj["symbols"] == SETS and obj["cases"] == cases() and obj["names"] == arms()
    assert obj["times"] == TIMES and obj["sources"] == SOURCES and obj["dev"] == development()
    assert len(set(chain.from_iterable(obj["tokens"].values()))) == 54
    meta = obj["meta"]
    dev = ROOT.parent/"recent"/"data"/(key+"_dev.json.gz")
    assert meta == json.loads(gzip.decompress(dev.read_bytes()))["meta"]
    assert (meta["name"], meta["revision"]) == IDENTITIES[key]
    assert meta["prefix"] == PREFIX and obj["tokens"]["ascii"] == meta["digits"][1:]
    assert not meta["bos"] and meta["dtype"] == "bfloat16"
    dev = np.array(obj["dev_values"])
    assert dev.shape[:2] == (29, 9) and np.array_equal(bfloat(dev), dev)
    native = dev.mean(0)
    vector = {"native": native, "native_one": native}
    geometry = {}
    assert set(obj["bank"]) == {s+"_"+k for s in SOURCES for k in SETS}
    for t, v in obj["bank"].items():
        raw = np.array(v)
        assert np.array_equal(bfloat(raw), raw)
        banks, geometry[t] = proposed(native, raw)
        vector.update({t+"_"+k: a for k, a in banks.items()})
        vector[t+"_one"] = raw
    assert set(vector) == set(obj["provided"])
    for name, bank in vector.items():
        assert np.array_equal(bfloat(bank), obj["provided"][name]), name
    return geometry


def read_outputs(obj):
    names = obj["names"]
    meta = obj["meta"]
    ab = np.array(meta["digits"]+meta["nl"])
    assert len(ab) == 11 and np.all(np.diff(ab) > 0)
    size = obj["bs"]
    blocks = obj["groups"]
    assert len(blocks) == math.ceil(len(cases())/size)
    for i, q in enumerate(blocks):
        count = min(size, len(cases())-i*size)
        ids = np.array(q["ids"])
        logits = np.array(q["scores"])
        assert ids.shape == (len(names), count, 4) and logits.shape == (4, len(names), count, 11)
        assert np.isfinite(logits).all() and np.array_equal(logits[:, 0], logits[:, 2])
        valid = np.isin(ids, ab)
        winner = ab[logits.argmax(-1)].transpose(1, 2, 0)
        assert np.array_equal(ids[valid], winner[valid])
    ids = np.concatenate([q["ids"] for q in blocks], axis=1)
    assert np.array_equal(ids[0], ids[2])
    result = np.full(ids.shape[:2], -1)
    # Require canonical digits and exact newline, ignore tokens after newline.
    x = (ids[..., None] == ab).argmax(-1)
    x = np.where(np.isin(ids, ab), x, -1)
    for width in [2, 3]:
        arr = x[..., :width]
        valid = (np.all((arr >= 0) & (arr < 10), axis=-1) & (arr[..., 0] > 0)
                 & (x[..., width] == 10))
        result[valid] = arr[valid] @ 10**np.arange(width-1, -1, -1)
    return dict(zip(names, result))


def evaluate(key):
    obj = json.loads(gzip.decompress((DATA/("notation_"+key+".json.gz")).read_bytes()))
    geometry = verify(obj, key)
    y = read_outputs(obj)
    left, old, target = np.array(cases()).T
    changed = old != target
    assert np.array_equal(y["base"][~changed], y["target"][~changed])
    expected = left*target
    hits = {k: v == expected for k, v in y.items()}
    clean = changed & (y["base"] == left*old) & hits["target"]
    repeats = [np.unique(y["base"][left == n]).size for n in np.unique(left)]
    def count(mask):
        return dict(all=int(mask.sum()), changed=int((mask & changed).sum()),
                    unchanged=int((mask & ~changed).sum()), clean=int((mask & clean).sum()),
                    by_symbol=[int((mask & changed & (target == d)).sum()) for d in range(1, 10)],
                    by_left=[int((mask & changed & (left == n)).sum()) for n in np.unique(left)])
    out = {}
    for k, v in hits.items():
        e = out[k] = count(v)
        e["old"] = count(y[k] == left*old)
        e["labels"] = scores_for_labels(y[k], left, target)
        if k.startswith(("math_", "item_")):
            context, symbol, _ = k.split("_")
            for name in ["base", "native", "plain_"+symbol,
                         *[context+"_"+symbol+"_"+t for t in (*BANKS, "one")]]:
                e[name] = dict(won=count(v & ~hits[name]), lost=count(~v & hits[name]))
    assert out["target"]["clean"] == clean.sum() and out["base"]["clean"] == 0
    return dict(geometry=geometry, outcomes=out, n_clean=int(clean.sum()),
                varying_base=int(sum(x > 1 for x in repeats)), counts=count(changed), bs=obj["bs"])


def output(path, lines):
    (ROOT.parent/"tables"/(path+".tex")).write_text("".join(" & ".join(map(str, row))+r" \\"+"\n"
                                                           for row in lines))


def main(partial=False):
    study, table, summary, labels_table, check = {}, [], [], [], []
    for key in MODELS:
        if partial and not (DATA/("notation_"+key+".json.gz")).exists():
            continue
        obj = study[key] = evaluate(key)
        y = obj["outcomes"]
        print(key, "n clean", obj["n_clean"], "varying", obj["varying_base"], "bs", obj["bs"])
        for k in ("base", "target", "native_one", "native"):
            a = y[k]
            print(k, a["changed"], a["clean"], a["all"], a["unchanged"])
        summary.append([MODEL[key], obj["n_clean"], *[y[k]["changed"] for k in
                        ("base", "target", "native_one", "native")], y["native"]["clean"],
                        y["native"]["all"]])
        for sym in SETS:
            row = [MODEL[key], LABEL[sym], y["plain_"+sym]["changed"]]
            info = [MODEL[key], LABEL[sym]]
            clean = [*info]
            for s in SOURCES:
                t = s+"_"+sym
                g = obj["geometry"][t]
                out = {k: y[t+"_"+k] for k in (*BANKS, "one")}
                row.extend(out[k]["changed"] for k in ("one", *BANKS))
                clean.extend(out[k]["clean"] for k in ("raw", "span", "remain"))
                info.extend([sum(j == 1 for j in g["rank"]), f'{100*g["fraction"]:.1f}'])
                for k in ("raw", "span"):
                    a = out[k]["labels"]
                    info.extend([a["matched"], a["exceed_or_equal"]])
            print("  ", *row)
            table.append(row)
            check.append(clean)
            labels_table.append(info)
    assert len(study) == len(MODELS) or partial
    output("symbol_transfer", table)
    output("symbol_clean", check)
    output("symbol_native", summary)
    output("symbol_labels", labels_table)
    (ROOT/"notation.json").write_text(json.dumps(study, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main("--partial" in sys.argv)
