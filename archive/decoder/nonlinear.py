"""Keep the dense MLP derivative and only selected nonlinear responses."""
from pathlib import Path

import numpy as np

from decode import DEFAULT, UPPER, Decoder, rms, silu

LAYERS = tuple(range(16, 24))
BUDGETS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
BUDGET = 128
METHODS = ("change", "pivot", "random0", "random1", "random2")
MODES = ("both", "gate", "cross", "quadratic", "point")


def names():
    return [f"size{size}" for size in BUDGETS] + list(METHODS) + list(controls())


def controls():
    all_heads = tuple((i, h) for i in UPPER for h in UPPER[i])
    opts = dict(
        add8=dict(reads=(*DEFAULT, "8R")),
        only8=dict(reads=(*DEFAULT[:-1], "8R")),
        no7=dict(reads=DEFAULT[:-1]),
        noheads=dict(omit_heads=all_heads),
        **{s: dict(mode=s) for s in MODES[1:]},
    )
    for i in LAYERS:
        opts["lose"+str(i)] = dict(disabled={i: True})
        opts["keep"+str(i)] = dict(disabled={j: True for j in LAYERS if j != i})
        opts["mean"+str(i)] = dict(omit=(i,))
    return opts


def derivative(g):
    p = np.exp(-np.logaddexp(0., -g))
    return p*(1.+g*(1.-p))


def second(g):
    p = np.exp(-np.logaddexp(0., -g))
    return p*(1.-p)*(2.+g*(1.-2.*p))


def residual(g, u, g0, u0):
    dg, du = g-g0, u-u0
    first = derivative(g0)*dg
    ds = silu(g)-silu(g0)
    return {
        "gate": (ds-first)*u0,
        "cross": ds*du,
        "quadratic": first*du+.5*second(g0)*dg*dg*u0,
    }


class Response(Decoder):
    """Except for the MLP, use exactly the same computation as decode.py."""

    def __init__(self, weights):
        super().__init__(weights)
        if int(self.w["derivatives"]) != 1:
            raise ValueError("Unknown derivative archive")

    def mlp(self, i, x, t, omit, mode, raw, disabled, record):
        if raw:
            raise ValueError("The derivative calculation uses no fitted correction")
        if mode == "exact":
            mode = "both"
        if mode not in MODES:
            raise ValueError("Unknown nonlinear control")
        w = self.w
        k = str(i)
        if i in omit:
            return w["mean"+k][t]
        anchor = w[("point" if mode == "point" else "mean")+k][t]
        y = rms(x, w["mnorm"+k])
        out = anchor + (y-w["input"+k][t])@w["jac"+k][t]
        size = len(w["channels"+k])
        if not size or i in disabled and disabled[i] is True:
            return out
        g0, u0 = w["g0"+k][t], w["u0"+k][t]
        g, u = y@w["gate"+k], y@w["up"+k]
        pieces = residual(g, u, g0, u0)
        if mode != "point":
            pieces = {s: part-w["avg_"+s+k][t] for s, part in pieces.items()}
        change = pieces["gate"]+pieces["cross"] if mode in ("point", "both") else pieces[mode]
        if i in disabled:
            change[:, np.isin(w["channels"+k], disabled[i])] = 0
        update = change@w["down"+k]
        if record is not None:
            record("linear"+k, t, out)
            record("remainder"+k, t, update)
            record("channel"+k, t, change)
        return out + update


def load(path=None, source=None):
    """Combine the ordinary input and attention tables with a separate MLP archive."""
    folder = Path(__file__).resolve().parent / "data"
    tables = Path(source) if source else folder / "decoder_original.npz"
    params = Path(path) if path else folder / "derivatives.npz"
    with np.load(tables, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files if not k.startswith(
            ("gate", "up", "down", "raw", "mnorm", "a0", "mean", "channels", "g0", "u0"))}
    with np.load(params, allow_pickle=False) as f:
        assert not set(d).intersection(f.files)
        for key in f.files:
            v = f[key]
            d[key] = v.astype(float) if v.dtype.kind == "f" else v
    return Response(d)


def main():
    import argparse
    from decode import chars
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    parser.add_argument("b", type=int)
    parser.add_argument("--new", action="store_true", help="Use the second demonstration set")
    parser.add_argument("--part", choices=(*MODES, "linear"), default="both")
    parser.add_argument("--remove", action="append", default=[], choices=(*DEFAULT, "8R"))
    parser.add_argument("--add-h8", action="store_true")
    parser.add_argument("--linearize", type=int, action="append", choices=LAYERS, default=[])
    parser.add_argument("--omit-mlp", type=int, action="append", choices=LAYERS, default=[])
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent / "data"
    decoder = load(source=source/("decoder_new.npz" if args.new else "decoder_original.npz"))
    selected = (*DEFAULT, "8R") if args.add_h8 else DEFAULT
    reads = tuple(s for s in selected if s not in args.remove)
    off = LAYERS if args.part == "linear" else args.linearize
    norms = {}

    def record(label, step, value):
        if label.startswith("remainder"):
            norms[step, int(label[len("remainder"):])] = float(np.linalg.norm(value[0]))
    ids, z = decoder.generate(args.n, args.b, reads=reads, disabled={i: True for i in off},
                              mode="both" if args.part == "linear" else args.part,
                              omit=args.omit_mlp, record=record if args.trace else None)
    print("Generated", repr(chars(ids[0])))
    if args.trace:
        print("Reads", " ".join(reads) or "none")
        print("Chosen / next token / margin / norms of nonlinear writes at M16 through M23")
        for t, digit in enumerate(ids[0]):
            top, runner = np.argsort(-z[0, t], kind="stable")[:2]
            margin = z[0, t, top]-z[0, t, runner]
            print(repr(chars([digit])), repr(chars([runner])), f"{margin:.3f}",
                  " ".join(f"{norms.get((t, i), 0.):.3f}" for i in LAYERS))
            if digit == 10:
                break


if __name__ == "__main__":
    main()
