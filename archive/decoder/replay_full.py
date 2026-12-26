"""Generate a float32 replication of the two main panels from the released weights."""
import argparse
import gzip
import json
import os
from pathlib import Path
import time

import numpy as np

from from_weights import Full, PREFIX, natural, timing, default_weights
from upper_cpu import DIGEST, REV

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "from_weights.json.gz"


def grid():
    demo = {(23, 4), (67, 5)}
    return [(n, b, d) for n in range(10, 100) if n//10 not in (2, 5, 8)
            for b in range(1, 10) for d in range(1, 10) if b != d
            if n*b >= 100 and n*d >= 100 and (n, b) not in demo and (n, d) not in demo]


def panel():
    # Extract only the requested operands. No activations or previous replies.
    path = ROOT.parent / "extension" / "0_mul.json"
    return [dict(base=c["base"], local=c["local"], donors=c["donors"])
            for c in json.loads(path.read_text())["cases"]]


def select(state, idx):
    return {k: v[idx] for k, v in state.items()}


def write(path, obs):
    tmp = path.with_suffix(".tmp")
    raw = json.dumps(obs, separators=(",", ":"), allow_nan=False).encode()
    tmp.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=default_weights())
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    assert a.batch > 0
    ps, cs = grid(), panel()
    assert len(ps) == 2510 and len(cs) == 160
    if a.pilot:
        ps, cs = ps[:8], cs[:4]
    model = Full(a.weights)
    meta = dict(revision=REV, sha256=DIGEST, prefix=PREFIX, numpy=np.__version__,
                batch=a.batch, threads=os.environ.get("OPENBLAS_NUM_THREADS"))
    result = dict(meta=meta, grid=dict(pairs=ps), timing=dict(cases=cs))
    start = time.time()

    def record(part, key, res):
        row = result[part].setdefault(key, {"ids": [], "gap": []})
        for field, array in zip(("ids", "gap"), res, strict=True):
            row[field].extend(array.tolist())

    def progress(part, n):
        print(part, n, f"{time.time()-start:.1f}s", time.ctime(), flush=True)

    # A unique row for each ordinary equation is sufficient to supply both sides.
    facts = sorted({(n, j) for n, b, d in ps for j in (b, d)})
    mapping = {pair: i for i, pair in enumerate(facts)}
    native = model.prompt(facts)
    ids, gap = native.run()
    progress("ordinary", len(facts))
    for off in range(0, len(ps), a.batch):
        chunk = ps[off:off+a.batch]
        src = [mapping[n, d] for n, b, d in chunk]
        orig = [mapping[n, b] for n, b, d in chunk]
        dst = native.select(orig)
        record("grid", "target", (ids[src], gap[src]))
        for key, value in natural(dst, select(native.state, src)):
            record("grid", key, value)
            if a.pilot:
                print(key, value[0][0], flush=True)
        progress("grid", off+len(chunk))
        del dst
    del native
    jobs = [(tuple(c["base"]), tuple(d), tuple(c["local"])) for c in cs for d in c["donors"]]
    isolated = sorted({pair for _, d, loc in jobs for pair in (d, loc)})
    little = model.prompt(isolated).state
    for off in range(0, len(jobs), a.batch):
        chunk = jobs[off:off+a.batch]
        dst = model.prompt([f for f, _, _ in chunk])
        for key, value in timing(dst, select(little, [isolated.index(d) for _, d, _ in chunk]),
                                 select(little, [isolated.index(c) for _, _, c in chunk])):
            record("timing", key, value)
            if a.pilot:
                print(key, value[0][0], flush=True)
        progress("timing", off+len(chunk))
        del dst
    if not a.pilot:
        write(OUT, result)
    else:
        for key, ref, skip in [("grid","precision",("M0","M0_block","pairs")),
                               ("timing","boundary_fp32",("cases",))]:
            fp = ROOT.parent / "circuit" / "data" / f"{ref}.json.gz"
            prior = json.loads(gzip.decompress(fp.read_bytes()))["arms"]
            for name, row in result[key].items():
                if name in skip:
                    continue
                same = np.all(np.array(prior[name])[:8, :4] == row["ids"], 1)
                print("prior", name, int(same.sum()))


if __name__ == "__main__":
    main()
