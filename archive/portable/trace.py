"""Inspect a first-digit decision and the exact effects of disabling individual connections."""
import argparse
import os
from pathlib import Path
import sys

# Some BLAS implementations spawn many threads even on a single small example.
for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np

BASE = Path(__file__).resolve().parent
if not (BASE/"compact").exists():
    BASE = BASE.parent
sys.path.insert(0, str(BASE/"compact"))
import late


def get_circuit(model, prompt, anchor):
    return late.load(BASE/"compact"/"data"/f"late_{model}_{prompt}_{anchor}.npz")


def readout(circuit, n, b):
    lower = circuit.lower
    base, low = lower.run(n, b)
    score, tail = circuit.finish(low)
    return base, low, score, tail


def edge_effects(circuit, n, b):
    """Delete each first-layer channel's contribution at the final lower layer only."""
    s = circuit.lower
    first, end = s.layers[0], s.layers[-1]
    _, initial = s.run(n, b)
    source, sink = s.blocks[first], s.blocks[end]
    channels = np.arange(source.start, source.stop)
    # Baseline, each single cut, then the whole cut.
    state = np.repeat(initial, len(channels)+2, axis=0)
    receiver = state.copy()
    receiver[np.arange(1, len(channels)+1), channels] = 0
    receiver[-1, source] = 0
    receiver[:, sink] = 0
    state[:, sink] = s.step(end, receiver)
    outputs = circuit.finish(state)[0]
    check = circuit.run(n, b, lower={"cut": True})[0]
    if not np.allclose(outputs[-1], check[0], atol=1e-9, rtol=1e-9):
        raise ArithmeticError("Independent cut check failed")
    return s.keys[channels-108, 1], outputs


def trace(circuit, n, b, top):
    s = circuit.lower
    first, end = s.layers[0], s.layers[-1]
    head = (7, 8) if first == 16 else (0, 3)
    base, low, score, upper = readout(circuit, n, b)
    order = np.argsort(-score[0], kind="stable")
    win, alt = order[:2]
    d = circuit.a
    weights = d["digit"][win]-d["digit"][alt]
    z = np.hstack([low[0], upper[0]])
    gap = score[0, win]-score[0, alt]
    print(f"Inputs {n} and {b}    |    First digit {win}    |    Runner-up {alt}")
    print(f"Score gap {gap:+.6f}")
    print()
    print(f"Contributions to the final score of {win} minus {alt}")
    parts = [("Fixed reference", d["offset"][win]-d["offset"][alt])]
    def add(label, section):
        parts.append((label, z[section]@weights[section]))
    add("Left read", slice(90))
    for j, h in enumerate(head):
        add("Right read H"+str(h), slice(90+9*j, 99+9*j))
    for core in (s, circuit):
        for i, cut in core.blocks.items():
            add(f"M{i} ({cut.stop-cut.start} channels)", cut)
    for label, v in parts:
        print(f"  {label:<25} {v:+10.6f}")
    total = sum(v for _, v in parts)
    if not np.isclose(total, gap, atol=1.e-9, rtol=1.e-9):
        raise ArithmeticError("Output contributions do not sum to the observed score gap")
    print(f"  {'Sum':<25} {total:+10.6f}")
    print()
    print("First digit after recomputing all downstream responses")
    cuts = [
        ("Hold all upper MLP changes at zero", int(base[0].argmax())),
        ("Add the separate lower responses", int(circuit.predict(n, b, inputs="add"))),
        ("Omit lower gate × up changes", int(circuit.predict(n, b, lower={"multiply": False}))),
        ("Omit upper gate × up changes", int(circuit.predict(n, b, multiply=False))),
    ]
    ids, results = edge_effects(circuit, n, b)
    assert np.allclose(results[0], score[0])
    cuts.append((f"Cut M{first} to M{end} in the lower circuit", int(results[-1].argmax())))
    for label, digit in cuts:
        print(f"  {label:<45} {digit}")
    if top:
        diff = results[1:-1, win]-results[1:-1, alt]-gap
        ranks = np.argsort(-abs(diff), kind="stable")[:top]
        print()
        print(f"Largest changes to the {win} vs {alt} score gap from single cuts at M{end}")
        print(f"  {'Source':<22}   Change    First digit")
        for j in ranks:
            label = f"M{first} channel {ids[j]}"
            print(f"  {label:<22} {diff[j]:+9.5f}        {int(results[j+1].argmax())}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=int, choices=range(10, 100), metavar="10..99")
    p.add_argument("right", type=int, choices=range(1, 10), metavar="1..9")
    p.add_argument("--model", choices=["q25", "q35s"], default="q35s")
    p.add_argument("--prompt", choices=["original", "fresh"], default="original")
    p.add_argument("--anchor", choices=["small", "large"], default="small")
    p.add_argument("--top", type=int, default=5, help="Number of individual cuts to display")
    a = p.parse_args()
    if a.top < 0:
        p.error("Use a nonnegative number of cuts")
    trace(get_circuit(a.model, a.prompt, a.anchor), a.left, a.right, a.top)


if __name__ == "__main__":
    main()
