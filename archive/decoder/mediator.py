"""Test the contribution of a selected tens channel in the released decoder."""
import json
import sys

import numpy as np

from decode import Decoder, load, rms, silu
from settings import DATA, TAGS, HERE, ROOT, HEADS, snapshot
from report import TEST, INDEX, TARGET, TWO, labels, hit, number, save

CHANNEL = 3533
TASKS = (("all", HEADS[22]), ("trio", (0, 4, 6)))
TRUTH = labels(TARGET)


class Branch(Decoder):
    def trace(self, heads=(), clamp=(), give=None, column="down"):
        self.heads = tuple((22, h) for h in heads)
        self.clamp = tuple(clamp)
        self.give = give
        self.col = column
        self.pos = np.flatnonzero(self.w["channels22"] == CHANNEL).item()
        return self.generate(*TEST.T)[0]

    def attention(self, i, x, t, past, omit):
        return super().attention(i, x, t, past, self.heads if (i, t) == (22, 1) else ())

    def mlp(self, i, x, t, omit, mode, raw, disabled, record):
        # x is the residual before M22, including the B22 attention write.
        u = super().mlp(i, x, t, omit, mode, raw, disabled, record)
        if i != 22:
            return u
        w = self.w
        h = rms(x, w["mnorm22"])
        a = silu(h@w["gate22"])*(h@w["up22"])
        if t == 1:
            self.at = a
            self.residual = x+u
        if t in self.clamp or (self.give is not None and t == 1):
            k = self.pos
            target = self.give[:, k] if self.give is not None else w["a022"][t, k]
            delta = target-a[:, k]
            vector = {"raw": w["raw22"][k], "down": w["down22"][k],
                      "extra": w["down22"][k]-w["raw22"][k]}[self.col]
            u = u+delta[:, None]*vector
        return u


def final_step(d, x):
    # There is no active attention at block 23.
    w = d.w
    x = x+w["background23"][1]
    x = x+d.mlp(23, x, 1, (), "exact", False, {}, None)
    return (rms(x, w["final"])@w["digit"].T).argmax(1)


def channelwise(d, base, delta):
    estimates = []
    for j in range(0, 128, 8):
        ids = np.arange(j, j+8)
        new = base[None]+delta[:, ids].T[..., None]*d.w["down22"][ids, None]
        z = final_step(d, new.reshape(-1, 896))
        estimates.append(z.reshape(len(ids), -1))
    return np.concatenate(estimates)


def summary(y):
    first = y[:, 0] == TRUTH[:, 0]
    second = first & (y[:, 1] == TRUTH[:, 1])
    tokens = hit(y)
    return dict(first=number(first), second=number(second), hit=number(tokens), short=number(tokens & TWO),
                long=number(tokens & ~TWO), both=number(~TWO & second))


def detail(y, base, pos):
    ok1 = (base[:, 0] == TRUTH[:, 0])
    matches = (y == TRUTH[:, 1]) & ok1
    count = matches.sum(1)
    switches = ((y != base[:, 1]) & ok1).sum(1)
    return dict(both=count.tolist(), switches=switches.tolist(),
                min=int(count.min()), max=int(count.max()), next=sorted(np.delete(count, pos).tolist())[::126],
                rank_low=int((count < count[pos]).sum()+1), rank_high=int((count > count[pos]).sum()+1),
                rank_change=int((switches > switches[pos]).sum()+1))


def inspect(tag):
    d = Branch(load(DATA/("decoder_"+tag+".npz")).w)
    full = d.trace()
    assert np.array_equal(full, np.array(snapshot("outputs_"+tag)["decoder"]["ids"])[INDEX])
    a, x = d.at, d.residual
    assert np.array_equal(final_step(d, x), full[:, 1])
    group = dict(active=full)
    group["fixed"] = d.trace(clamp=range(4))
    assert np.array_equal(group["fixed"], Decoder(d.w).generate(*TEST.T, disabled={22: [CHANNEL]})[0])
    for j in range(4):
        group["q"+str(j)] = d.trace(clamp=[j])
    result = {}
    w = d.w
    k = d.pos
    sets = dict(fixed=channelwise(d, x, w["a022"][1]-a))
    assert np.array_equal(sets["fixed"][k], group["q1"][:, 1])
    for title, heads in TASKS:
        group[title] = d.trace(heads)
        b, z = d.at, d.residual
        assert np.array_equal(final_step(d, z), group[title][:, 1])
        assert np.array_equal(group[title][:, 0], full[:, 0])
        group[title+"_take"] = d.trace(give=b)
        for v in ("down", "raw", "extra"):
            group[title+"_"+v] = d.trace(heads, give=a, column=v)
        if title == "all":
            sets["restore"] = channelwise(d, z, a-b)
            sets["remove"] = channelwise(d, x, b-a)
            assert np.array_equal(sets["restore"][k], group[title+"_down"][:, 1])
            assert np.array_equal(sets["remove"][k], group[title+"_take"][:, 1])
    result["scores"] = {name: summary(q) for name, q in group.items()}
    result["comparison"] = {name: detail(y, group["all"] if name == "restore" else full, k)
                            for name, y in sets.items()}
    result["columns"] = w["channels22"].tolist()
    result["source"] = k
    coef = w["down22"][k]
    col = w["raw22"][k]
    result["correction"] = dict(relative=float(np.linalg.norm(coef-col)/np.linalg.norm(col)),
                                cosine=float((coef@col)/(np.linalg.norm(coef)*np.linalg.norm(col))))
    for name, scores in result["scores"].items():
        if name not in ("q0", "fixed"):
            assert scores["first"] == result["scores"]["active"]["first"]
    print(tag, {k: (v["second"], v["hit"]) for k, v in result["scores"].items()}, flush=True)
    print(tag, {label: (r["min"], r["max"], r["rank_change"], r["next"])
                for label, r in result["comparison"].items()}, flush=True)
    return result


def render(data):
    labels_ = ["All responses", "Hold 3533", "Hold at E", "Hold second", "Hold third", "Hold fourth"]
    for t in ("Four", "Three"):
        labels_ += [t+" off", t+" into 3533", "Restore 3533", "Original column", "Correction alone"]
    rows = []
    keys = list(data["original"]["scores"])
    assert len(labels_) == len(keys)
    for name, key in zip(labels_, keys):
        row = [name]
        for tag in TAGS:
            z = data[tag]["scores"][key]
            row += [z[q] for q in ("first", "second", "short", "long", "hit", "both")]
        rows.append(row)
    save("scalar", rows)


def main():
    data = {}
    for tag in TAGS:
        if "--partial" in sys.argv and not (DATA/("outputs_"+tag+".json.gz")).is_file():
            continue
        data[tag] = inspect(tag)
    if len(data) == 2:
        render(data)
    (HERE/"mediator_results.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
