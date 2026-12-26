"""Fixed development scales and channel-space predictions. Uses only NumPy."""
import numpy as np

from factors import TRAIN
from native_plan import channel_order, estimates
from native_report import read

METHODS = ("exact", "additive", "adjusted", "wrong", "centered",
           "global", "layer", "channel", "two", "add_fit", "table_fit", "row", "size", "reflect")


def regression(y, x, group):
    """One gain per unique label. The unprojected target is the actual displacement."""
    v = np.empty(y.shape[-1])
    for i in np.unique(group):
        flag = group == i
        a, b = x[TRAIN][:, :, flag].ravel(), y[TRAIN][:, :, flag].ravel()
        v[flag] = (a@b)/(a@a)
    return v


def setup(key):
    rule, ids, layer, channels, groups = channel_order(key)
    order = np.column_stack((layer, channels))
    digits, z, _, _, act = read(key, "original", order)
    unscaled = estimates(rule, ids, layer, z[0], z[1:])
    y = act[0]-act[1]
    p = unscaled["exact"]
    a = unscaled["additive"]
    c = unscaled["centered"]
    assert np.allclose(a+c, p)
    gains = {"global": regression(y, p, layer*0), "layer": regression(y, p, layer),
             "channel": regression(y, p, np.arange(len(layer))),
             "main": regression(y, a, layer), "mix": regression(y, c, layer)}
    out = {m: unscaled[m] for m in METHODS[:5]}
    for method in ("global", "layer", "channel"):
        out[method] = p*gains[method]
    out["two"] = a*gains["main"]+c*gains["mix"]
    out["add_fit"] = a*gains["main"]
    out["table_fit"] = np.broadcast_to(y[TRAIN].mean(0), y.shape)
    out["row"] = p-p.mean(1, keepdims=True)
    out["size"] = a.copy()
    out["reflect"] = (a+c[::-1])*gains["layer"]
    for i in rule.blocks:
        w = layer == i
        norm = lambda x: np.linalg.norm(x[:, :, w], axis=-1, keepdims=True)
        out["size"][:, :, w] *= norm(out["layer"])/np.maximum(norm(a), 1e-9)
        # Orthogonality of A and C makes two independent regressions equivalent
        # to a joint two-column least squares fit on the development inputs.
        flatten = lambda x: x[TRAIN][:, :, w].reshape(-1)
        l, r = flatten(a), flatten(c)
        assert abs(l@r)/(np.linalg.norm(l)*np.linalg.norm(r)) < 1.e-11
        beta = np.linalg.lstsq(np.stack([l, r], 1), flatten(y), rcond=None)[0]
        assert np.allclose(beta[0], gains["main"][w])
        assert np.allclose(beta[1], gains["mix"][w])
        assert np.allclose(norm(out["size"]), norm(out["layer"]))
    assert tuple(out) == METHODS and all(np.isfinite(x).all() for x in out.values())
    return order, gains, out


def conditions(kind):
    # Source applies only to the two selected heads. Activate at E, stop before
    # the first predicted token. Channel controls are defined against Live/Mean
    # in ordinary runs and against Ordinary/Read in the substitution test.
    if kind == "native":
        arms = dict(live=("live", "", ""), mean=("pair", "", ""),
                    sham_live=("live", "live", ""), sham_mean=("pair", "mean", ""),
                    first=("first", "", ""), second=("second", "", ""),
                    rest=("rest", "", ""), all=("all", "", ""), table=("table", "", ""),
                    restore_all=("pair", "live", ""), hold_all=("live", "mean", ""))
        for pred in METHODS:
            arms[pred] = ("pair", "mean", pred)
        for pred in ("exact", "additive", "layer", "two", "channel"):
            arms["minus_"+pred] = ("live", "live", pred)
    else:
        assert kind == "transfer"
        arms = dict(live=("live", "", ""), read=("pair", "", ""),
                    sham_live=("live", "live", ""), sham_read=("pair", "read", ""),
                    first=("first", "", ""), second=("second", "", ""),
                    restore_all=("live", "read", ""), hold_all=("pair", "live", ""))
        for pred in METHODS:
            arms[pred] = ("live", "live", pred)
        # Formula-supplied channel activations with the read intact.
        for pred in ("exact", "additive", "layer", "channel", "two", "size", "reflect", "add_fit"):
            arms["with_"+pred] = ("pair", "live", pred)
    assert len(arms) == 30
    return arms
