"""Fixed input restrictions for the real-question backgrounds."""
import numpy as np

from cutset import plans
from settings import snapshot


def restrictions():
    opts = plans(snapshot("cutset_dev")["choices"])
    full = opts["all"]
    pair = full & ~opts["all_early2"]
    early = full & ~opts["all_early"]
    assert np.argwhere(pair).tolist() == [[10, 4, 3], [14, 13, 3]]
    out = {k: opts[k] for k in ("b4", "b8", "p90000", "p95000", "p99000",
                                "all_only16", "all_drop16", "all_no7", "all_no8", "all_no78")}
    out["b8_pair"] = opts["b8"] | pair
    out["all_only16_pair"] = opts["all_only16"] | pair
    out["b8_early"] = opts["b8"] | early
    assert len({v.tobytes() for v in out.values()}) == len(out)
    return out


def controls():
    opts = plans(snapshot("cutset_dev")["choices"])
    return {"all": opts["all"], "constant": opts["constant"]}
