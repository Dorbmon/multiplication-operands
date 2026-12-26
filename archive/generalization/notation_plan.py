"""Exact cases, fixed label-free transformations and intervention names."""
import numpy as np
from panel_shift import DEV, ROOT, DATA

SETS = {
    "ascii": list("123456789"),
    "full": list("１２３４５６７８９"),
    "han": list("一二三四五六七八九"),
    "formal": list("壹贰叁肆伍陆柒捌玖"),
    "word": "one two three four five six seven eight nine".split(),
    "letter": list("ABCDEFGHI")
}
BANKS = ("raw", "center", "span", "remain")
TIMES = "23×4=92\n67×5=335\n"
SOURCES = {"math": TIMES+"24×", "item": "Item\n"}
MODELS = {"q25": (16, [7, 8]), "q35s": (15, [0, 3])}


def cases():
    left = [n for n in range(10, 100) if n//10 not in DEV]
    rows = [[n, (j+2) % 9+1, d] for j, n in enumerate(left) for d in range(1, 10)
            if (n, d) != (67, 5)]
    assert len(rows) == 539 and sum(b != d for n, b, d in rows) == 479
    assert all((n, b) != (67, 5) for n, b, d in rows)
    return rows


def development():
    return [n for n in range(10, 100) if n//10 in DEV and n != 23]


def proposed(native, bank):
    assert native.shape == bank.shape and len(native) == 9
    center = native.mean(0)
    z = native-center
    x = bank-bank.mean(0)
    _, sv, vt = np.linalg.svd(z, full_matrices=False)
    assert sv[7] > 1.e-6*sv[0] and sv[8] < 1.e-6*sv[7]
    a = (x@vt[:8].T)@vt[:8]
    b = x-a
    assert abs((a*b).sum()) < np.square(x).sum()*1.e-8
    def norm(v):
        return np.linalg.norm(v, axis=1, keepdims=True)
    def match(v):
        assert np.linalg.norm(v) > np.linalg.norm(x)*1.e-8
        return v*(np.linalg.norm(z)/np.linalg.norm(v))
    cosine = (x/norm(x))@(z/norm(z)).T
    ranks = 1+(cosine > np.diag(cosine)[:, None]).sum(1)
    info = dict(singular=sv.tolist(), fraction=float(np.square(a).sum()/np.square(x).sum()),
                cosine=cosine.tolist(), near=(1+cosine.argmax(1)).tolist(), rank=ranks.tolist(),
                gain=[float(np.linalg.norm(z)/np.linalg.norm(v)) for v in (a, b)])
    values = dict(raw=bank, center=center+x, span=center+match(a), remain=center+match(b))
    assert tuple(values) == BANKS and all(np.isfinite(v).all() for v in values.values())
    return values, info


def arms():
    return ["base", "target", "sham", "native", "native_one", *["plain_"+name for name in SETS],
            *[s+"_"+k+"_"+c for s in SOURCES for k in SETS for c in (*BANKS, "one")]]
