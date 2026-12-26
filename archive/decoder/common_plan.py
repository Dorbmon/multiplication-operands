"""Orthogonal split of the output of heads that share the same value."""
from dataclasses import dataclass
import numpy as np

SEEDS = (2371, 7901, 2309, 239, 133)
SCALES = {"one": 1., "opposite": -1., "half": .5, "twice": 2.}
ROUTES = ("block", "only", "subtract", "direct")
STAGES = ("A16","M16",*[f"{x}{z}" for z in range(17,24) for x in ("A","M")],"Digits")
EFFECTS = ("native","unit","small")


def construct(a,b):
    """Compute and verify the maps in double precision without test data."""
    a, b = np.asarray(a, dtype="f8"), np.asarray(b, dtype="f8")
    assert a.shape == b.shape == (896,64)
    both = np.column_stack((a,b))
    assert np.linalg.matrix_rank(both) == 128
    choices = {k: z*b for k,z in SCALES.items()}
    for i,seed in enumerate(SEEDS):
        q,r = np.linalg.qr(np.random.default_rng(seed).normal(size=(64,64)))
        choices["random"+str(i)] = b @ (q*np.sign(r.diagonal()))
    out = {}
    for name, partner in choices.items():
        d = a-partner
        r = np.linalg.qr(d)[0]
        c = a-r @ (r.T @ a)
        q = np.linalg.qr(c)[0]
        assert np.linalg.matrix_rank(c) == np.linalg.matrix_rank(d) == 64
        assert np.linalg.norm(r.T@q) < 1.e-10
        assert np.linalg.norm((q@(q.T@partner))-c) < 1.e-10
        assert np.linalg.norm(q@(q.T@both)+r@(r.T@both)-both) < 1.e-10
        out[name] = {"q": q, "c": c, "d": d}
    return out


@dataclass(frozen=True)
class Option:
    heads: str = "78"
    space: str = ""
    part: str = ""
    matched: bool = False
    route: str = ""


def plans(ordinary):
    out = {name:Option(name) for name in ("base","7","8","78")}
    if not ordinary:
        out.update({k:Option(k) for k in ("gain","sum7","sum8")})
    for name in [*SCALES, *["random"+str(i) for i in range(len(SEEDS))]]:
        if ordinary and name != "one":
            continue
        for heads in (("7","8","78") if name=="one" else ("78",)):
            for part in ("common","rest"):
                for match in ([False] if ordinary else [False,True]):
                    key = "_".join([heads,name,part])+("_size" if match else "")
                    out[key] = Option(heads,name,part,match)
    if not ordinary:
        for route in ROUTES:
            out["78_"+route] = Option(route=route)
            for part in ("common","rest"):
                out["78_one_"+part+"_"+route] = Option("78","one",part,False,route)
    return out
