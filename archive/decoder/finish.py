"""Complete the top restorations from the exact batches used in the M22 screen."""
import base64
import sys

import numpy as np
import torch

from intact import BS, WIDTH, CELL, FOUR, Runs, Model, Cache, dev_centers, metadata
from settings import snapshot, write, test


def winner_table(obs):
    a = []
    for part in obs["groups"]:
        raw = part["ranks"]["restore"]["ids"]
        a.append(np.frombuffer(base64.b64decode(raw, validate=True), dtype="<i4").reshape(WIDTH+3, BS))
    return np.hstack(a)


def alternatives(obj):
    table = winner_table(obj)[3:]
    first = np.array([r[0] for q in obj["groups"] for r in q["branches"]["native"]["ids"]])
    truth = np.array([[int(k)+15 for k in str(n*b)[:2]] for n, b in obj["rows"]])
    # Only select the strongest alternative for an additional evaluation.
    count = ((table == truth[:, 1]) & (first == truth[:, 0])).sum(1)
    count[CELL] = -1
    # Positions 0 and 1 of the first group are the unchanged and all-change
    # controls. Their offset from the first tested channel is -3 and -2.
    return [CELL, int(count.argmax()), -3, -2]


class Save(Cache):
    def update(self, k, v, layer_idx, cache_kwargs):
        self.combined = super().update(k, v, layer_idx, cache_kwargs)
        return self.combined


def complete(s, b, n, incoming, a0, a1, width, candidate, expected):
    level = b.past.layers[23]
    t = b.r+2
    b.past.crop(t+1)
    # The pre-E, R and E caches precede the edit, and are identical for all groups.
    prefix = [v[:, :, :t] for v in (level.keys, level.values)]
    past = Save(prefix, width)
    pos = torch.tensor([t], device=incoming.device)
    rope = s.m.model.rotary_emb(incoming, pos[None])
    start = (candidate+3)//width*width
    indices = ([-1, WIDTH, CELL, *range(WIDTH)]+[-1]*width)[start:start+width]
    j = candidate+3-start
    assert indices[j] == {-3: -1, -2: WIDTH}.get(candidate, candidate)
    selected = torch.tensor(indices, device=incoming.device)
    mask = torch.arange(WIDTH, device=incoming.device)[None, :] == selected[:, None]
    mask |= selected[:, None] == WIDTH
    channels = torch.where(mask[:, None], a1[None], a0[None]).reshape(n*width, 1, WIDTH)
    residual = incoming.repeat(width, 1, 1)+s.layers[22].mlp.down_proj(channels)
    h = s.layers[23](residual, past_key_values=past, position_embeddings=rope, use_cache=True,
                     position_ids=pos[None], cache_position=pos, attention_mask=None)
    pred = s.m.lm_head(s.m.model.norm(h))[:, 0].argmax(-1).view(width, n)
    end = min(len(expected), start+width)
    assert np.array_equal(pred.cpu().numpy()[:end-start], expected[start:end])
    # Only B23 is downstream of the altered M22 output at the same query.
    level.keys, level.values = [v[j*n:(j+1)*n].clone() for v in past.combined]
    second = pred[j]
    tail = [second]
    for step in (2, 3):
        b.i = step
        y = b.step(tail[-1][:, None], None)
        tail.append(y.argmax(-1))
    return torch.stack(tail, 1)


@torch.inference_mode()
def run(tag):
    obj = snapshot("intact_"+tag)
    targets = alternatives(obj)
    s = Model(obj["prefix"])
    assert metadata() == obj["meta"] and obj["rows"] == test()
    seen = winner_table(obj)
    means = dev_centers(s)
    groups = []
    for j, group in enumerate(obj["groups"]):
        idx = slice(j*BS, (j+1)*BS)
        r = Runs(s, means, test()[idx])
        a = r.trial("native")
        b = r.trial("four", FOUR, means)
        assert r.out == {k: group["branches"][k] for k in r.out}
        out = []
        for k in targets:
            rem = complete(s, r.b, BS, b["incoming"], b["channels"], a["channels"],
                           obj["width"], k, seen[:, idx])
            assert np.array_equal(rem[:, 0].cpu().numpy(), seen[k+3, idx])
            out.append(torch.cat([b["ids"][:, :1], rem], 1).tolist())
        groups.append(out)
    write("finish_"+tag, dict(meta=metadata(), tag=tag, width=obj["width"], bs=BS,
                                targets=targets, ids=groups))
    print(tag, targets, "all compared tokens agree", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
        torch.cuda.empty_cache()
