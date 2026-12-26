"""NumPy standalone first-digit program with 128 lower and 256 upper channels."""
import argparse
from pathlib import Path

import numpy as np
from program import Circuit


def load(path):
    with np.load(path, allow_pickle=False) as a:
        return Extended({k: a[k] for k in a.files})


class Extended:
    def __init__(self, data):
        self.lower = Circuit({k: v for k, v in data.items() if not k.startswith("upper_")})
        self.a = a = {k[6:]: v for k, v in data.items() if k.startswith("upper_")}
        self.keys = a["channels"]
        self.layers = np.unique(self.keys[:, 0]).tolist()
        self.q = len(a["gram"])
        q0 = self.lower.q
        if self.keys.shape != (256, 2) or self.q != q0+256:
            raise ValueError("Expected 256 upper channels")
        if self.layers[0] <= self.lower.layers[-1]:
            raise ValueError("Upper and lower layers must be disjoint")
        self.blocks = {}
        for i in self.layers:
            idx = np.flatnonzero(self.keys[:, 0] == i)
            assert np.array_equal(idx, np.arange(idx[0], idx[-1]+1))
            self.blocks[i] = slice(int(q0+idx[0]), int(q0+idx[-1]+1))
        assert np.array_equal(a["offset"], self.lower.a["offset"])
        assert a["digit"].shape == (10, self.q) and a["fold"].shape == (10, q0)
        assert np.allclose(a["gram"][:q0, :q0], self.lower.a["gram"], atol=1e-12, rtol=1e-12)

    def finish(self, x, omit=(), fold=False, **kwargs):
        """Return scores and upper changes, or a single linearized digit projection."""
        if fold:
            return self.a["offset"] + x @ self.a["fold"].T, None
        c = np.zeros((len(x), self.q))
        c[:, :self.lower.q] = x
        for i in self.layers:
            if i not in omit:
                c[:, self.blocks[i]] = Circuit.step(self, i, c, **kwargs)
        return self.a["offset"] + c @ self.a["digit"].T, c[:, self.lower.q:]

    def run(self, n, b, lower=None, inputs="both", **kwargs):
        """Pass independent inputs through both sets of MLPs. All later attention is fixed."""
        low = lower or {}
        if inputs in ("add", "mixed"):
            # At two mean reads all entries are zero, so the sum needs no correction.
            additive = self.lower.run(n, b, heads=(), **low)[1]+self.lower.run(n, b, left=False, **low)[1]
            x = additive if inputs == "add" else self.lower.run(n, b, **low)[1]-additive
        elif inputs == "skip":
            x = self.lower.start(n, b)
        elif inputs == "both":
            x = self.lower.run(n, b, **low)[1]
        else:
            raise ValueError(inputs)
        return self.finish(x, **kwargs)

    def predict(self, n, b, **kwargs):
        s, _ = self.run(n, b, **kwargs)
        return s.argmax(1).reshape(np.broadcast(n, b).shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run a 384-channel first-digit predictor")
    p.add_argument("file", type=Path)
    p.add_argument("left", type=int)
    p.add_argument("right", type=int)
    p.add_argument("--fold", action="store_true", help="Use the tangent at the mean of the full upper path")
    args = p.parse_args()
    print(int(load(args.file).predict(args.left, args.right, fold=args.fold)))
