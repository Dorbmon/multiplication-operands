"""Fresh test for components selected on the first 160 multiplication cases."""

from trace import Replay
from study import Study, save
import torch

s = Study(0, "mul", 80)
r = Replay(s, False)
clean = r.native
cache = s.capture([11], [f for f in s.facts if f[0] < 10])[11]
delta = torch.stack([cache[d] - cache[l] for _, d, l in r.jobs])
data = s.meta
data["facts"] = s.facts
data["clean"] = s.generate([(f, None, None) for f in s.facts])
data["matched"] = r.clean
data["sham"] = r.run(11, torch.zeros_like(delta))
data["tests"] = {}
tests = data["tests"]
r.native = {}
tests["full"] = r.run(11, delta, record=True)
edited = r.native
for head in [7, 8, (7, 8), None, 0]:
    r.native = clean
    tests[f"restore_{head}"] = r.run(11, delta, "attn16", head)
    r.native = edited
    tests[f"insert_{head}"] = r.run(restore="attn16", head=head)
    r.native = {**edited, "mlp20": clean["mlp20"]}
    tests[f"insert_{head}_clean20"] = r.run(restore=["attn16", "mlp20"], head=head)
r.native = clean
tests["restore_mlp20"] = r.run(11, delta, "mlp20")
r.native = edited
tests["insert_mlp20"] = r.run(restore="mlp20")
save("confirm.json", data)
