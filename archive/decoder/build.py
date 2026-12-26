"""Fit the fixed masks once and score all free-decoding controls. CPU only."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

import extract
import fit
from conditions import conditions, masks, alternate
from decode import Decoder, load, chars
from settings import DATA, MAIN, TAGS, LEVELS, RIDGE, RANDOM, development, grid, test, trial, write
import validate


def save(path, arrays):
    assert all(np.isfinite(v).all() for v in arrays.values())
    part = path.with_suffix(".tmp.npz")
    np.savez_compressed(part, **arrays)
    part.replace(path)


def decode(d, rows, **kwargs):
    residual = []
    def record(key, t, v):
        if key == "output":
            residual.append(v)
    y, z = d.generate(*np.asarray(rows).T, record=record, **kwargs)
    assert z.shape == (len(rows), 4, 11) and np.array_equal(y, z.argmax(2)) and np.isfinite(z).all()
    return y, z, residual


def assess(d, rows, path, verify):
    y, z, vectors = decode(d, rows)
    out = dict(ids=y.tolist(), digit_scores=z.tolist())
    if verify:
        out["full_vocab"] = validate.vocabulary(path, d.w["digit"], vectors, z).tolist()
    return out


def main(pilot=False):
    torch.set_num_threads(1)
    start = time.time()
    w, path = extract.weights()
    fixed, ref = extract.pack(w, extract.load_bank("original"))
    _, tape, tokens, scores = fit.record_full(fixed, w)
    ranks = dict(fit.selection(w, tape))
    assert set(ranks) == set(LEVELS)
    versions = {}
    errors = {}
    for label, method, size in masks():
        versions[label], errors[label] = fit.combine(w, tape, ranks, method, size)
    main = "pivot"+str(MAIN)
    primary = versions[main]
    # No test run or arithmetic labels until all selections are frozen.
    if not pilot:
        write("selection", dict(rows=development(), dev_ids=tokens.tolist(), dev_logits=scores.tolist(),
              order=ranks, ridge=RIDGE, seeds=RANDOM, errors=errors))
    for tag in TAGS:
        if pilot and tag != "original":
            continue
        rows = grid() if not pilot else grid()[::34]
        bank = extract.load_bank(tag)
        data, early = extract.pack(w, bank)
        arrays = {**data, **primary}
        d = Decoder(arrays)
        for param in conditions().values():
            d.generate(*np.asarray(rows[:4]).T, **param)
        teacher = Decoder({**data, **{s+str(i): w[s+str(i)] for s in ("gate", "up", "down", "mnorm")
                                      for i in LEVELS}})
        out = dict(rows=rows, tag=tag, meta=trial(tag)["meta"], tests={}, masks={})
        out["teacher"] = assess(teacher, rows, path, not pilot)
        print(tag, "teacher", time.ctime(), flush=True)
        checks = extract.verify_first(data, early, rows, np.array(out["teacher"]["ids"]))
        out["initial"] = checks
        out["decoder"] = assess(d, rows, path, not pilot)
        out["checks"] = validate.compare(w, bank, early, arrays, rows)
        print(tag, "max errors", max(checks), out["checks"], flush=True)
        for mask, _, _ in masks():
            net = Decoder({**data, **versions[mask]})
            out["masks"][mask] = [net.generate(*np.asarray(rows).T, raw=r)[0].tolist()
                                  for r in (False, True)]
        for label, params in conditions().items():
            out["tests"][label] = d.generate(*np.asarray(rows).T, **params)[0].tolist()
        out["cycle"] = d.generate(*np.asarray(alternate(rows)).T)[0].tolist()
        assert out["tests"]["base"] == out["decoder"]["ids"] == out["masks"][main][0]
        assert out["tests"]["raw"] == out["masks"][main][1]
        if not pilot:
            target = DATA/("decoder_"+tag+".npz")
            save(target, arrays)
            check = load(target)
            assert check.generate(*np.asarray(rows).T)[0].tolist() == out["decoder"]["ids"]
            write("outputs_"+tag, out)
            test_set = {tuple(x) for x in test()}
            for label, y in (("teacher", out["teacher"]["ids"]), *out["tests"].items()):
                print(tag, label, sum(chars(v)==str(n*b)+"\n" for (n, b), v in zip(rows, y)
                                      if (n, b) in test_set), flush=True)
    print("finished", round(time.time()-start, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot", action="store_true")
    main(ap.parse_args().pilot)
