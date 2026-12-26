"""Treatments for linearizing the response to a multiplier switch."""
from nonlinear import LAYERS, BUDGET, METHODS
from settings import DEMO, TAGS, snapshot


def cases():
    return [[n,b,d] for n in range(10,100) if n//10 not in (2,5,8)
            for b in range(1,10) if n*b>=100 and (n,b) not in DEMO["original"]
            for d in range(1,10) if b!=d and n*d>=100 and (n,d) not in DEMO["original"]]


def masks():
    checks = snapshot("derivation")["checks"]
    out = {}
    for i in LAYERS:
        ranks = checks[str(i)]["order"]
        out[i] = {s: sorted(ranks[s][:BUDGET]) for s in ["response", *METHODS]}
    return out


def prefix(tag):
    assert tag in TAGS
    return "".join(f"{n}*{b}={n*b}\n" for n, b in DEMO[tag])


def arms():
    names = ["read", "identity", "hold", "linear", "direct", "rebuilt", "gate", "cross",
             "quadratic", "response", "removed", *METHODS, "early", "late", "first", "later"]
    return names+[f"{op}{i}" for i in LAYERS for op in ("lose", "keep", "hold")]


def action(name, i, t):
    if name == "early":
        return "linear" if i<=20 else "read"
    if name == "late":
        return "linear" if i>20 else "read"
    if name == "first":
        return "linear" if t==0 else "read"
    if name == "later":
        return "linear" if t else "read"
    if name.startswith("hold") and name != "hold":
        return "hold" if name == f"hold{i}" else "read"
    if name.startswith("lose"):
        return "linear" if name == f"lose{i}" else "read"
    if name.startswith("keep"):
        return "read" if name == f"keep{i}" else "linear"
    return name
