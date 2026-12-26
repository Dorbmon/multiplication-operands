"""A fixed calculation in the coordinates of two operand reads and 128 MLP channels.

Only NumPy is needed. Inputs are numbers, outputs are scores for the first
digit under a fixed background. No equation answers are stored here.
"""
from pathlib import Path
import argparse

import numpy as np


def load(path):
    with np.load(path, allow_pickle=False) as z:
        data = {k: v for k, v in z.items()}
    return Circuit(data)


def silu(x):
    return x * np.exp(-np.logaddexp(0., -x))


def slope(x):
    v = np.exp(-np.logaddexp(0., -x))
    return v * (1 + x*(1-v))


class Circuit:
    """Column-vector formula, evaluated in batches of rows."""
    def __init__(self, arrays):
        self.a = arrays
        self.keys = arrays["channels"]
        self.layers = np.unique(self.keys[:, 0]).tolist()
        self.q = arrays["gram"].shape[0]
        if self.q != 236 or self.keys.shape != (128, 2):
            raise ValueError("This program expects 108 input columns and 128 channels")
        self.blocks = {}
        for i in self.layers:
            idx = np.flatnonzero(self.keys[:, 0] == i)
            assert np.array_equal(idx, np.arange(idx[0], idx[-1]+1))
            self.blocks[i] = slice(int(108+idx[0]), int(109+idx[-1]))
        assert arrays["digit"].shape == (10, self.q) and arrays["offset"].shape == (10,)
        assert arrays["gram"].shape == (self.q, self.q) and np.isfinite(arrays["gram"]).all()

    def start(self, n, b, left=True, heads=(0, 1)):
        n, b = np.broadcast_arrays(np.asarray(n), np.asarray(b))
        if not (np.issubdtype(n.dtype, np.integer) and np.issubdtype(b.dtype, np.integer)):
            raise ValueError("Use integer inputs")
        if np.any((n < 10) | (n > 99) | (b < 1) | (b > 9)):
            raise ValueError("Expected 10 <= left <= 99 and 1 <= right <= 9")
        x = np.zeros((n.size, self.q))
        ix = np.arange(n.size)
        if left:
            x[ix, n.ravel()-10] = 1.
        for h in heads:
            if h not in (0, 1):
                raise ValueError("Head positions are 0 and 1 in the ordered pair")
            x[ix, 90+h*9+b.ravel()-1] = 1.
        return x

    def step(self, i, c, vary_rms=True, curved=True, multiply=True, linear=False):
        """Return changes in all selected activations at the specified layer."""
        h = self.a
        key = str(i)
        r0 = float(h["den"+key])  # squared reference denominator including epsilon
        ref = h["base"+key]
        g0, u0 = ref/np.sqrt(r0)
        x = c @ h["connections"+key].T
        if linear:
            # Directional derivative including the derivative of the denominator.
            g, u = np.split(x/np.sqrt(r0), 2, axis=1)
            t = (c @ h["cross"+key])[:, None]/r0
            return (g-t*g0)*(slope(g0)*u0)+silu(g0)*(u-t*u0)
        if vary_rms:
            quad = np.sum((c @ h["gram"])*c, axis=1)
            r2 = r0 + 2*(c @ h["cross"+key]) + quad
            if np.any(r2 <= 0):
                raise ValueError("Invalid RMS denominator")
            denominator = np.sqrt(r2)[:, None]
        else:
            denominator = np.sqrt(r0)
        g, u = np.split((x+ref.reshape(1, -1))/denominator, 2, axis=1)
        dg = silu(g)-silu(g0) if curved else slope(g0)*(g-g0)
        du = u-u0
        ans = dg*u0 + silu(g0)*du
        return ans+dg*du if multiply else ans

    def run(self, n, b, left=True, heads=(0, 1), omit=(), through_first=False,
            cut=False, cut_all=False, omit_skip=False, channel_mask=None, **kwargs):
        """Return the ten scores and the coordinates of the computed change."""
        c = self.start(n, b, left, heads)
        initial, last = self.layers[0], self.layers[-1]
        for i in self.layers:
            if i not in omit:
                h = c
                if i == last and (cut or cut_all):
                    h = c.copy()
                    if cut_all:
                        h[:, 108:] = 0
                    else:
                        h[:, self.blocks[initial]] = 0
                v = self.step(i, h, **kwargs)
                if channel_mask is not None:
                    sl = self.blocks[i]
                    v *= channel_mask[sl.start-108:sl.stop-108]
                c[:, self.blocks[i]] = v
            if through_first and i == initial:
                # From here on, right input can travel only through the
                # changes produced by the first MLP in the selected range.
                c[:, 90:108] = 0.
        if omit_skip:
            c[:, :108] = 0.
        return self.a["offset"] + c @ self.a["digit"].T, c

    def predict(self, n, b):
        scores, _ = self.run(n, b)
        return scores.argmax(1).reshape(np.broadcast(n, b).shape)


def main():
    parser = argparse.ArgumentParser(description="Predict the first digit using only the reduced circuit")
    parser.add_argument("file", type=Path)
    parser.add_argument("left", type=int)
    parser.add_argument("right", type=int)
    args = parser.parse_args()
    print(int(load(args.file).predict(args.left, args.right)))


if __name__ == "__main__":
    main()
