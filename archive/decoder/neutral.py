"""Replace disabled reads by all 261 constituent questions, one at a time."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from cutset import Bank, Full, PROMPTS, prefix
from eight import Generate
from neutral_plan import controls, restrictions
from replay_cutset import digest
from settings import DATA, HERE, development, test
from upper_cpu import default_weights, REV, DIGEST


def save(path, **kw):
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **kw)
    tmp.replace(path)


def run(model, use):
    rec = model(use)
    return np.asarray(rec["ids"], dtype=np.int32), np.asarray(rec["gap"], dtype="f4").min(1)


def cpu_check(bank, source, values, active, observed, gap):
    copy = bank.constant
    bank.constant = values
    ix = np.arange(0, len(gap), 90)
    cpu, delta = bank.decode(source[:, :, ix], active)
    bank.constant = copy
    return np.array([len(ix), (cpu != observed[ix]).any(1).sum(),
                     np.abs(delta.min(1)-gap[ix]).max()], dtype="f8")


def signature(meta, opts):
    h = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    for name, use in opts.items():
        h.update(name.encode())
        h.update(use.tobytes())
    for module in ("neutral", "neutral_plan", "eight", "cutset", "from_weights", "upper_cpu", "settings"):
        h.update((HERE/(module+".py")).read_bytes())
    return h.hexdigest()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", choices=list(PROMPTS))
    p.add_argument("--weights", type=Path, default=default_weights())
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    opts = {**restrictions(), **controls()}
    m = Full(args.weights)
    model = Generate(m, args.device)
    for tag in args.runs:
        rows = test()
        if args.pilot and args.device == "cpu":
            rows = rows[::100]
        demo = PROMPTS[tag]
        m.set_prefix(demo)
        bank = Bank(m)
        source = bank.supply(rows)
        questions = development()
        raw = prefix(m, [f"{a}*{d}" for a, d in questions])
        assert np.array_equal(raw.mean(2, dtype="f8").astype("f4"), bank.constant)
        meta = dict(tag=tag, prefix=demo, sha256=DIGEST, revision=REV, numpy=np.__version__,
                    torch=str(torch.__version__), device=args.device, source=digest(source),
                    right=digest(bank.right), mean=digest(bank.constant), raw=digest(raw),
                    names=list(opts), rows=rows, questions=questions)
        model.set_inputs(bank, source)
        uid = signature(meta, opts)
        stage = Path(os.getenv("TRIAL_CACHE", HERE/".cache"))/("neutral_"+tag)/uid
        if not args.pilot:
            stage.mkdir(parents=True, exist_ok=True)
        parts = []
        print("start", tag, len(rows), time.ctime(), flush=True)
        for j in range(-1, len(questions)):
            if args.pilot and j > 0:
                break
            path = stage/f"{j}.npz"
            if not args.pilot and path.is_file():
                with np.load(path) as prev:
                    parts.append(dict(prev))
                continue
            values = bank.constant if j < 0 else raw[:, :, j]
            model.constant = model.tensor(values[:, :, None].copy())
            part = {"index": j, "ids": [], "margin": [], "cpu": []}
            for name, active in opts.items():
                if name == "all" and j >= 0:
                    # No entry from the new background is accessed.
                    i = meta["names"].index("all")
                    ids, gap = parts[0]["ids"][i], parts[0]["margin"][i]
                else:
                    ids, gap = run(model, active)
                if name == "constant":
                    assert (ids == ids[0]).all()
                if j in (0, 130, 260) and name in ("b4", "b8_pair", "all_only16", "p90000", "all_no78"):
                    stats = cpu_check(bank, source, values, active, ids, gap)
                    part["cpu"].append(stats)
                    if args.pilot:
                        print("match", name, *stats, flush=True)
                        assert stats[1] == 0 and stats[2] < .003
                part["ids"].append(ids)
                part["margin"].append(gap)
            if not args.pilot:
                save(path, **part)
            parts.append(part)
            if (j+1) % 9 == 0 or args.pilot:
                print("neutral", tag, j+1, len(questions), time.ctime(),
                      torch.cuda.max_memory_reserved()/2**30, flush=True)
        if args.pilot:
            continue
        assert [int(p["index"]) for p in parts] == list(range(-1, 261))
        comparisons = [c for part in parts for c in part["cpu"]]
        save(DATA/f"neutral_{tag}.npz", meta=json.dumps(meta), cpu=comparisons,
             ids=np.stack([p["ids"] for p in parts]), margin=np.stack([p["margin"] for p in parts]))


if __name__ == "__main__":
    main()
