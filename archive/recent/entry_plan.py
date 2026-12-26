"""Eight mixtures of the embedding, token mixer and first MLP."""
import itertools
from panel import ALT_PREFIX
from checkpoints import PREFIX

KEYS = ("q25", "q35s", "q35m", "q35b")
PROMPTS = {"original":PREFIX, "new":ALT_PREFIX}
MASKS = ["".join(x) or "none" for i in range(4) for x in itertools.combinations("IAM",i)]
MODES = ("all","supply","stop","pair","restore")
CONDITIONS = [(mode,mask) for mode in MODES for mask in MASKS]
# The shadow for pair is a recipient with ordinary reads.
# The shadow for restore carries the full mixture without interception.
SHADOWS = [(mode+"ref",mask) for mode in ("pair","restore") for mask in MASKS]
NAMES = ["clean","target"]+[mode+"_"+mask for mode,mask in CONDITIONS+SHADOWS]


def indices():
    idx = {k:i for i,k in enumerate(NAMES)}
    def at(name):
        return [idx[name+"_"+mask] for mask in MASKS]
    return idx, {k:at(k) for k in (*MODES,"pairref","restoreref")}
