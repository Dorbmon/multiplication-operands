"""Counterfactuals for ordinary arithmetic, ordered in the original channel ranking."""
import numpy as np

from algebra import candidates, centered, fit, right_spaces, terms
from factors import Rule, name
from transport_plan import prior_masks

CANDIDATES = ("product1", "product4", "harmonic2", "tensor4", "reverse")
RANKS = ("rank1", "rank2", "rank4")


def conditions():
    # Value change, channel reference, prediction, scope.
    out = dict(live=("live", "", "", ""), mean=("pair", "", "", ""),
               sham_live=("live", "live", "", "all"), sham_mean=("pair", "mean", "", "all"))
    for side in ("first", "second", "rest", "all", "table"):
        out[side] = (side, "", "", "")
    for tag in ("all", "early", "last", "shared"):
        out["restore_" + tag] = ("pair", "live", "", tag)
        out["supply_" + tag] = ("pair", "mean", "exact", tag)
        out["hold_" + tag] = ("live", "mean", "", tag)
    for pred in ("additive", "adjusted", "centered", "wrong", "gate_left", "up_left",
                 "right", *CANDIDATES, *RANKS):
        out["give_" + pred] = ("pair", "mean", pred, "all")
    for pred in ("exact", "additive", "centered"):
        out["remove_" + pred] = ("live", "live", pred, "all")
    return out


def cases():
    return [[n, b] for n in range(10, 100) for b in range(1, 10)]


def channel_order(key):
    rule = Rule(name(key, "original", "small"))
    ids = rule.selection()[:128]
    layers, channels = np.asarray([rule.block(i) for i in ids]).T
    masks = prior_masks(key)
    for i in rule.blocks:
        assert sorted(channels[layers == i]) == masks[i]["selected"]
    shared = np.asarray([c in masks[i]["shared"] for i, c in zip(layers, channels)])
    groups = dict(all=np.ones(128, dtype=bool), last=layers == rule.blocks[-1],
                  early=layers != rule.blocks[-1], shared=shared)
    return rule, ids, layers, channels, groups


def estimates(rule, ids, layers, z0, zb):
    """All formulae use only the original extraction and the model's 10 reference activations."""
    k, raw = terms(rule, ids)
    left, right = [g[:, ids][:, None] * u[:, ids][None] for g, u in rule.rawpairs]
    assert np.allclose(left+right, raw)
    first = np.broadcast_to(zb[None] - z0.reshape(1, 1, -1), raw.shape)
    total = first + raw
    add = total - k
    assert np.allclose(centered(total), k) and np.allclose(centered(add), 0)
    adjusted = add.copy()
    for i in rule.blocks:
        chosen = layers == i
        norm = lambda x: np.linalg.norm(x[:, :, chosen], axis=2, keepdims=True)
        adjusted[:, :, chosen] *= norm(total) / np.maximum(norm(add), 1.e-9)
    out = dict(exact=total, additive=add, adjusted=adjusted, centered=k,
               wrong=first+raw[::-1], gate_left=first+left, up_left=first+right,
               right=first)
    for title, basis in candidates():
        if title in CANDIDATES:
            out[title] = add + fit(basis, k)[0]
    for title, estimate in right_spaces(k):
        if title in RANKS:
            out[title] = add + estimate
    assert set(out) == {p for _, _, p, _ in conditions().values() if p}
    assert all(q.shape == (90, 9, 128) and np.isfinite(q).all() for q in out.values())
    return out
