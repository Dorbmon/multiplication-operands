"""Check both portable decoders, count exact products and recover the tables offline."""
import json
from pathlib import Path
import sys
import numpy as np

from conditions import conditions, masks, alternate
from decode import load
from settings import (ACTIVE, DATA, HERE, ROOT, LEVELS, MAIN, BUDGETS, METHODS, RANDOM,
                      RIDGE, TAGS, grid, test, development, snapshot, trial)

MAIN_LABEL = "pivot"+str(MAIN)
FACTS = np.asarray(grid())
TEST = np.asarray(test())
LEFT, RIGHT = TEST.T
TARGET = LEFT*RIGHT
INDEX = (LEFT-10)*9+RIGHT-1
DEV = np.asarray(development())
DI = (DEV[:, 0]-10)*9+DEV[:, 1]-1
TWO = TARGET < 100
ALL_HEADS = ("7R", "8R", "10U", "11U", "11T")
LABELS = {
    "intact": "Intact", "bf": "Restricted bf16", "teacher": "Teacher",
    "teacher_v": "Teacher full", "base": "Compressed", "base_v": "Compressed full",
    "raw": "No correction", "no_nonlinear": "No MLPs", "only20": "Only M20",
    "drop": "Drop product", "linear": "Gate tangent", "none": "No later heads",
    "zeros": "Older digits zero", "add8": "Add H8", "right8": "H8 for H7",
    "units": "Units only", "no_left": "No left", "no_input": "No reads",
}


def number(x):
    return int(np.count_nonzero(x))


def rows_equal(y, v):
    """Exact sequence equivalence through the first newline, including failures."""
    same = y == v
    ended = np.cumsum(np.pad(v[:, :-1] == 10, ((0, 0), (1, 0))), axis=1) > 0
    return (same | ended).all(1)


def alphabet(v):
    x = np.array(v)
    return np.where(x == 198, 10, np.where((x >= 15) & (x <= 24), x-15, -1-x))


def labels(values):
    return np.array([[int(c) for c in str(v)]+[10]+[0]*(3-len(str(v))) for v in values])


def hit(y):
    return rows_equal(y, labels(TARGET))


def estimates(x):
    names, inv = np.unique(LEFT, return_inverse=True)
    multiple = np.random.default_rng(19183).multinomial(len(names), np.ones(len(names))/len(names), 10000)
    d = multiple@np.bincount(inv)
    samples = (multiple@np.bincount(inv, weights=x))/d
    return dict(gain=number(x > 0), loss=number(x < 0), avg=float(100*x.mean()),
                interval=np.quantile(100*samples, [.025, .975]).tolist())


def measure(a, ref, live, keep):
    assert a.shape == ref.shape == live.shape == (539, 4)
    valid = hit(a)
    good = hit(ref)
    stop = np.where((a == 10).any(1), (a == 10).argmax(1), 4)
    target = labels(TARGET)
    right_length = np.where(TWO, 2, 3)
    return dict(hit=number(valid), first=number(a[:, 0] == target[:, 0]),
                second=number((a[:, :2] == target[:, :2]).all(1)), length=number(stop == right_length),
                short=number(valid & TWO), long=number(valid & ~TWO), old=number(valid & good),
                same=number(rows_equal(a, ref)), match=number(rows_equal(a, live)),
                filtered=number(valid & keep), nfiltered=number(keep))


def check_outputs(t, data, label, rows):
    obj = data[label]
    ids, scores = np.array(obj["ids"]), np.array(obj["digit_scores"])
    assert scores.shape == (810, 4, 11) and np.isfinite(scores).all() and rows == grid()
    assert np.array_equal(scores.argmax(-1), ids)
    v = alphabet(obj["full_vocab"])
    assert ((v < 0) | (v == ids)).all()
    return ids[INDEX], v[INDEX]


def test_one(tag, selection, other=None):
    prev = trial(tag)
    data = snapshot("outputs_"+tag)
    capture = snapshot("reference_"+tag)
    assert capture["meta"] == data["meta"] == prev["meta"]
    assert capture["tag"] == tag == data["tag"] and data["rows"] == grid()
    assert capture["test"] == prev["ids"]["constant"] and capture["heads"] == ACTIVE
    assert capture["prefix"] == prev["prefix"] and capture["bs"] == 200
    # Rebatching a bf16 model can change near-tied choices.  The original
    # test row order must match the earlier archive exactly (checked above).
    batch = {}
    all_ids = alphabet(capture["all"])
    assert all_ids.shape == (810, 4)
    for split, indices in (("dev", DI), ("test", INDEX)):
        original = alphabet(capture[split])
        rebatched = all_ids[indices]
        assert original.shape == rebatched.shape
        changed = ~rows_equal(original, rebatched)
        batch[split] = dict(tokens=number(original != rebatched), sequences=number(changed),
                            inputs=FACTS[indices][changed].tolist())
    batch["all_order_hit"] = number(hit(all_ids[INDEX]))
    assert max(data["initial"]) < 1.e-10 and max(data["checks"].values()) < 1.e-8
    assert len(data["initial"]) == 20 and set(data["checks"]) == {"folded", "raw"}
    arm = dict(intact=alphabet(prev["ids"]["native"]), bf=alphabet(capture["test"]))
    arm["teacher"], arm["teacher_v"] = check_outputs(tag, data, "teacher", data["rows"])
    y, arm["base_v"] = check_outputs(tag, data, "decoder", data["rows"])
    assert list(data["masks"]) == [k for k, _, _ in masks()]
    assert list(data["tests"]) == list(conditions())
    d = load(DATA/("decoder_"+tag+".npz"))
    for i in LEVELS:
        k = str(i)
        chosen = selection["order"][k]["pivot"][:MAIN]
        assert np.array_equal(d.w["channels"+k], np.sort(chosen))
        for name in ("channels", "g0", "u0", "a0", "mean", "down", "raw", "gate", "up"):
            if other is not None:
                assert np.array_equal(d.w[name+k], other.w[name+k])
    # Re-run the portable decoder and its uncorrected version for all 810 inputs.
    v, logits = d.generate(*FACTS.T)
    assert v.tolist() == data["decoder"]["ids"] == data["tests"]["base"]
    assert np.max(np.abs(logits-data["decoder"]["digit_scores"])) < 1.e-8
    assert d.generate(*FACTS.T, raw=True)[0].tolist() == data["tests"]["raw"]
    cycled = np.asarray(alternate(grid()))
    jj = (cycled[:, 0]-10)*9+cycled[:, 1]-1
    assert np.array_equal(v[jj], data["cycle"])
    for k, array in data["tests"].items():
        assert np.asarray(array).shape == (810, 4) and np.min(array) >= 0 and np.max(array) <= 10
        arm[k] = np.asarray(array)[INDEX]
    assert np.array_equal(y, arm["base"])
    assert np.unique(arm["no_input"], axis=0).shape[0] == 1
    for col, key in ((0, "no7R"), (1, "no_left")):
        for val in np.unique(FACTS[:, col]):
            a = np.array(data["tests"][key])[FACTS[:, col] == val]
            assert np.all(a == a[0])
    if tag == "original":
        assert np.array_equal(np.array(data["teacher"]["ids"])[DI], selection["dev_ids"])
        assert np.allclose(np.array(data["teacher"]["digit_scores"])[DI],
                           selection["dev_logits"], rtol=0, atol=1.e-8)
    overlap = np.array([(x, y) not in {(87, 3), (21, 4), (58, 6)} for x, y in test()])
    assert overlap.all()  # All worked examples of the new prompt use development tens.
    keep = np.array([int(str(x)[0]) not in (2, 5, 8) for x in LEFT])
    assert keep.all()
    summary = {k: measure(a, arm["teacher"], arm["intact"], keep) for k, a in arm.items()}
    compare = {}
    for k in ("teacher", "intact", "raw", "drop", "linear", "none", "no7R", "noM20", "add8"):
        compare[k] = estimates(hit(arm["base"]).astype(int)-hit(arm[k]))
    multi = {}
    for name, outputs in data["masks"].items():
        assert np.array(outputs).shape == (2, 810, 4)
        assert np.min(outputs) >= 0 and np.max(outputs) <= 10
        multi[name] = [measure(np.array(x)[INDEX], arm["teacher"], arm["intact"], keep) for x in outputs]
    assert multi[MAIN_LABEL] == [summary["base"], summary["raw"]]
    outcomes = np.array(data["tests"]["base"])
    all_correct = rows_equal(outcomes, labels(FACTS.prod(1)))
    summary_all = dict(all=number(all_correct), dev=number(all_correct[DI]),
                       original_demo=bool(all_correct[(67-10)*9+4]))
    result = dict(groups=summary, differences=compare, sizes=multi, extra=summary_all, batch=batch,
                  errors={**data["checks"], "initial": max(data["initial"])})
    for param in ("teacher", "base"):
        # The full alphabet can first diverge from the restricted one only
        # by producing a token outside the scoring alphabet.
        assert np.all(~hit(arm[param+"_v"]) | hit(arm[param]))
    print(tag, {k: v["hit"] for k, v in summary.items()}, result["extra"], flush=True)
    return result, d


def save(name, rows):
    path = ROOT/"tables"/("decoder_"+name+".tex")
    path.write_text("".join(" & ".join(map(str, row))+r" \\"+"\n" for row in rows))


def render(both, choice):
    summary, budget, effects, fitting = [], [], [], []
    for k in both["original"]["groups"]:
        title = LABELS.get(k, k.replace("no", "Omit ").replace("H", ".H") if k.startswith("noA") else
                           k.replace("no", "Omit "))
        row = [title]
        for tag in TAGS:
            v = both[tag]["groups"][k]
            row.extend(v[t] for t in ("hit", "short", "long", "first", "length", "old", "same", "match"))
        summary.append(row)
    for label, method, m in masks():
        row = [method if method != "pivot" else "QR", m*8]
        for tag in TAGS:
            for cell in both[tag]["sizes"][label]:
                row.extend(cell[t] for t in ("hit", "first", "old"))
        budget.append(row)
    for k in both["original"]["differences"]:
        row = [LABELS.get(k, k.replace("no", "Omit "))]
        for tag in TAGS:
            e = both[tag]["differences"][k]
            row.extend([e["gain"], e["loss"], *[f"{q:.1f}" for q in (e["avg"], *e["interval"])]])
        effects.append(row)
    for i in LEVELS:
        name = str(i)
        row = [i]
        order = choice["order"][name]
        first = set(order["pivot"][:MAIN])
        row += [*order["pivot"][:3], len(first & set(order["variance"])), len(first & set(order["norm"]))]
        row.extend(f"{choice['errors'][MAIN_LABEL][name][s]:.3f}" for s in ("raw", "corrected", "norm"))
        fitting.append(row)
    for name, rows in (("scores", summary), ("effects", effects), ("sizes", budget), ("fit", fitting)):
        save(name, rows)


def main():
    selection = snapshot("selection")
    assert selection["rows"] == development() and len(DI) == 261 and len(INDEX) == 539
    assert number(TWO) == 141 and number(~TWO) == 398 and selection["ridge"] == RIDGE
    assert selection["seeds"] == list(RANDOM) and not set(DI) & set(INDEX)
    assert set(LEFT//10).isdisjoint(DEV[:, 0]//10)
    for i in LEVELS:
        bank = selection["order"][str(i)]
        assert tuple(bank) == METHODS
        for m, cols in bank.items():
            assert len(set(cols)) == len(cols) == (max(BUDGETS) if m == "pivot" else MAIN)
            assert 0 <= min(cols) <= max(cols) < 4864
    both = {}
    base = None
    for tag in TAGS:
        if "--partial" in sys.argv and not (DATA/("outputs_"+tag+".json.gz")).is_file():
            continue
        both[tag], base = test_one(tag, selection, base)
    if len(both) == len(TAGS):
        render(both, selection)
    (HERE/"results.json").write_text(json.dumps(both, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
