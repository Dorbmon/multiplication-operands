"""Recreate the exact-answer counts for the free NumPy decoder."""
import os

# Use one thread for the small matrix products, unless explicitly configured.
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np

from decode import DEFAULT, ROOT, load, chars
from nonlinear import LAYERS, load as load_derivatives


def audit(model, expected, derived=False):
    rows = np.asarray([(n, b) for n in range(10, 100) for b in range(1, 10)
                       if n//10 not in (2, 5, 8) and (n, b) != (67, 5)])
    n, b = rows.T
    assert rows.shape == (539, 2)
    # Targets enter this external check only. Do not pass them to the decoder.
    targets = [str(i*j)+"\n" for i, j in rows]
    tests = {"decoder": {}, "raw": {"raw": True}, "remove H7": {"reads": DEFAULT[:-1]},
             "add H8": {"reads": DEFAULT+("8R",)}, "hold M20": {"omit": (20,)},
             "hold M22.3533": {"disabled": {22: [3533]}}}
    if derived:
        tests = {"decoder": {}, "linear MLPs": {"disabled": {i:True for i in LAYERS}},
                 "gate": {"mode":"gate"}, "product": {"mode":"cross"},
                 "remove H7": tests["remove H7"], "add H8": tests["add H8"], "hold M20": tests["hold M20"],
                 "linearize M20": {"disabled": {20:True}},
                 "linearize 3533": tests["hold M22.3533"]}
    for (name, params), count in zip(tests.items(), expected, strict=True):
        y, z = model.generate(n, b, **params)
        assert z.shape == (539, 4, 11) and np.isfinite(z).all()
        assert np.array_equal(z.argmax(axis=-1), y)
        exact = sum(chars(x) == target for x, target in zip(y, targets))
        print(f"{name:15} {exact:3} / 539", flush=True)
        assert exact == count, (name, count, exact)
        if name == "remove H7":
            # For fixed n no right-input route remains in this calculation.
            for v in np.unique(n):
                assert np.unique(y[n == v], axis=0).shape[0] == 1
            assert np.max([np.ptp(z[n == v], axis=0).max() for v in np.unique(n)]) < 1.e-8
    for n, b in ((9, 7), (23, 10), (101, 2), (60, 0), (10, 3.0)):
        try:
            model.generate(n, b)
            raise AssertionError((n, b))
        except ValueError:
            pass


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the checks")
    for tag, counts in (("original", (199, 155, 12, 224, 30, 182)),
                        ("new", (219, 152, 11, 244, 24, 200))):
        print(tag)
        audit(load(ROOT/"data"/f"decoder_{tag}.npz"), counts)
    for tag, counts in (("original", (213, 11, 13, 91, 17, 235, 42, 67, 212)),
                        ("new", (202, 10, 12, 81, 15, 222, 30, 60, 199))):
        print("Dense derivative",tag)
        audit(load_derivatives(source=ROOT/"data"/f"decoder_{tag}.npz"), counts, True)
    print("Verified both calculations on both demonstration sets.")
