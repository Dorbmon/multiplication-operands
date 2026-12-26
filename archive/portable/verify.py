"""Verify the packaged predictors without a checkpoint, network or GPU."""
import hashlib
from pathlib import Path
import sys

# Import the local trace script even if another module is called trace.
import importlib.util
spec = importlib.util.spec_from_file_location("check_trace", Path(__file__).with_name("trace.py"))
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)
import numpy as np
from program import load
sys.path.insert(0, str(demo.BASE/"digit_rule"))
import predict


def main():
    manifest = demo.BASE/"SHA256SUMS"
    if manifest.exists():
        lines = manifest.read_text().splitlines()
        for line in lines:
            value, name = line.split("  ", 1)
            if hashlib.sha256((demo.BASE/name).read_bytes()).hexdigest() != value:
                raise ValueError(f"Unexpected content of {name}")
        print(f"Checked {len(lines)} SHA-256 hashes")
    n, b = np.repeat(np.arange(10, 100), 9), np.tile(np.arange(1, 10), 90)
    number = n*b
    truth = np.array([int(str(x)[0]) for x in number])
    held = (~np.isin(n//10, [2, 5, 8])) & ~((n == 67) & (b == 5))
    long = held & (number >= 100)
    short = held & ~long
    if (long.sum(), short.sum()) != (398, 141):
        raise ValueError("Unexpected test sets")
    def hits(y, mask=long):
        return int(np.count_nonzero(mask & (y == truth)))
    expected = {
        "q25": [(198, 212, 48, 77), (242, 229, 79, 83), (229, 229, 90, 83), (233, 235, 110, 67)],
        "q35s": [(167, 367, 127, 101), (251, 379, 154, 112), (171, 384, 153, 101), (252, 381, 165, 121)],
    }
    for model, table in expected.items():
        rule = predict.load_rule(model)
        if len(rule["terms"]) != 128:
            raise ValueError("Unexpected number of interaction terms")
        counts = [hits(np.array([predict.predict(rule, int(i), int(j), k) for i, j in zip(n, b)]))
                  for k in (0, 128)]
        print(model, "separate table rule, additive and 128 terms", counts)
        if counts != {"q25": [124, 301], "q35s": [111, 159]}[model]:
            raise ValueError("Rule validation failed")
        j = 0
        for p in ("original", "fresh"):
            for a in ("small", "large"):
                base = load(demo.BASE/"compact"/"data"/f"{model}_{p}_{a}.npz")
                c = demo.get_circuit(model, p, a)
                y = c.predict(n, b)
                if not np.array_equal(base.predict(n, b), c.lower.predict(n, b)):
                    raise ValueError("First 128 channels disagree")
                ablate = c.predict(n, b, inputs="add")
                scores = (hits(base.predict(n, b)), hits(y), hits(ablate), hits(y, short))
                print(model, p, a, scores)
                if scores != table[j]:
                    raise ValueError(f"Expected {table[j]}")
                demo.edge_effects(c, 30, 7)
                j += 1
    print("All 8 calculations passed")


if __name__ == "__main__":
    main()
