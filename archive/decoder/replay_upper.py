"""Record a float32 NumPy replay without reading any GPU results or answer labels."""

import argparse
import time
from itertools import product
from pathlib import Path

import numpy as np
from settings import TAGS, test, write
from upper_cpu import DIGEST, REV, Upper, default_weights, read_weights


def main(weights):
    # Once per checkpoint. Use the same batch size for all conditions.
    bs = 90
    rows = test()
    w = read_weights(weights)
    t = time.perf_counter()
    output = {
        "sha256": DIGEST,
        "revision": REV,
        "numpy": np.__version__,
        "bs": bs,
        "rows": rows,
        "runs": {},
        "example": {},
    }
    for tag in TAGS:
        u = Upper(w, tag)
        run = output["runs"][tag] = {}
        choices = (
            (
                "four",
                "all",
                "without_11T",
                "without_10U",
                "without_11U",
                "without_7R",
                "rest",
                "keys",
                "values",
                "recent",
                "digit",
            )
            if tag == "original"
            else ("four",)
        )
        for c in choices:
            parts = [u.generate(rows[i : i + bs], c) for i in range(0, len(rows), bs)]
            ids, gaps = [np.concatenate(a) for a in zip(*parts, strict=True)]
            run[c] = {"ids": ids.tolist(), "gaps": gaps.tolist()}
            print(tag, c, len(ids), round(time.perf_counter() - t, 2), "s", flush=True)
        # Interactive example. All ways of alternating two multipliers at H7.
        output["example"][tag] = {
            "".join(map(str, seq)): u.generate([[34, 6]], right_at=seq)[0][0].tolist()
            for seq in product((3, 6), repeat=4)
        }
    write("upper_numpy", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=default_weights())
    main(p.parse_args().weights)
