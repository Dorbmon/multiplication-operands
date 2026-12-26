"""Swap components between genuine prompts differing only in the multiplier."""

from study import Study, save
from trace import Replay

s = Study(0, "mul", 80)
r = Replay(s, False)
jobs = r.jobs
alternative = [((n, d), source, f) for (n, b), source, f in jobs for d in [source[1]]]
for (n, d), _, _ in alternative:
    s.ids[n, d] = s.encode(n, d)
alt = Replay(s, False, alternative)
data = {"original": r.clean, "changed": alt.clean, "swap": {}}
for direction, base, source in [("forward", r, alt), ("reverse", alt, r)]:
    native = base.native
    base.native = source.native
    for head in [0, 7, 8, (7, 8), None]:
        data["swap"][f"{direction}_{head}"] = base.run(restore="attn16", head=head)
    data["swap"][direction + "_mlp20"] = base.run(restore="mlp20")
    base.native = native
save("natural.json", data)
