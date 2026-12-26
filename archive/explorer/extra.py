"""Selections and display counts directly from the source measurements."""
import base64
from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parents[1]


def natural_examples(raw, dec):
    """Keep just the same-answer panel, with the third input also verified."""
    facts = raw['pairs']
    diagnostic = np.load(P/'circuit/data/representations.npz')
    truth = {tuple(x): dec(ids.tolist()) for x, ids in zip(diagnostic['facts'], diagnostic['clean'])}
    chosen = []
    for i, (n, b, d) in enumerate(facts):
        p = n*b
        m, rem = divmod(p, d)
        if rem or truth.get((m, d)) != p:
            continue
        if dec(raw['arms']['clean'][i]) == p and dec(raw['arms']['target'][i]) == n*d:
            chosen.append(i)
    assert len(chosen) == 404
    return chosen, dict(pairs=[facts[i] for i in chosen], meta=raw["meta"],
                        arms={k: [v[i] for i in chosen] for k, v in raw["arms"].items()})


def numeral(ids):
    # Both studies emit one token per digit and use 198 for the newline.
    seq = list(map(int, ids))
    if 198 not in seq:
        return None
    seq = seq[:seq.index(198)]
    if len(seq) not in (2, 3) or seq[0] == 15 or not all(15 <= i <= 24 for i in seq):
        return None
    return int("".join(str(i - 15) for i in seq))


def screen(read, tag):
    paths = ['decoder/data/'+file+'_'+tag for file in ('intact', 'finish')]
    intact, final = map(read, paths)
    facts = intact["rows"]
    assert final["targets"] == [3533, 640, -3, -2] and len(facts) == 539
    assert len(intact["groups"]) == 7
    seq = np.concatenate(final["ids"], axis=1)
    assert seq.shape == (4, 539, 4)
    actual = np.array([[int(x)+15 for x in str(n*b)[:2]] for n, b in facts])
    first = seq[0, :, 0] == actual[:, 0]
    info = []
    for k in ('restore', 'take', 'mean'):
        p = [np.frombuffer(base64.b64decode(g["ranks"][k]["ids"], validate=True), dtype="<i4")
             .reshape(4867, 77) for g in intact["groups"]]
        board = np.hstack(p)
        if k == 'restore':
            assert np.array_equal(seq[:, :, 1], board[[3536, 643, 0, 1]])
        hits = first & (board == actual[:, 1])
        score = hits.sum(1)
        assert score[2] == score[3536]
        info.append(base64.b64encode(score.astype("<u2").tobytes()).decode("ascii"))
    idx = [2, 3, 1, 0]
    labels = ['Four heads at their means', 'Restore every M22 channel',
              'Restore channel 640', 'Restore channel 3533']
    cases = [[pair, *[numeral(seq[k, i]) for k in idx]] for i, pair in enumerate(facts)]
    correct = [sum(row[j+1] == row[0][0]*row[0][1] for row in cases) for j in range(4)]
    assert correct == ([486, 507, 491, 505] if tag == 'original' else [491, 510, 497, 508])
    start = next(i for i, (c, old, all_, best, target) in enumerate(cases)
                 if old != target and best != target and all_ == target == c[0]*c[1] and old)
    suffix = 'Original' if tag == 'original' else 'Fresh'
    return dict(mode='screen', subject='One M22 channel', model='Qwen2.5-0.5B · '+suffix,
                paths=paths, goals=[0]*4, labels=labels, ids=cases, correct=correct, exceptions={},
                first=start, counts=info,
                note='At the second prediction in block 22, hold H0, H3, H4 and H6 at their means. Restore the indicated channel responses from the unmodified network. This replay uses the channel screen’s batch layout.')


def assigned(read, tag, partial):
    paths = ['expert/data/joint_'+tag, 'expert/data/'+tag]
    record, facts = map(read, paths)
    assert record["meta"]["digits"] == list(range(15, 25)) and record["meta"]["nl"] == [198]
    token = np.array(record["results"]["ids"])
    assert token.shape == (9, 9, 398)
    samples = [facts["facts"][i] for i in record["index"]]
    first = samples.index([30, 5])
    case, css = [], []
    for g in range(1, 9):
        for i, (n, b) in enumerate(samples):
            assert token[0, 0, i] == n*b//100+15
            if g == n*b//100:
                continue
            values = [int(token[e, v, i])-15 for e, v in ((g, 0), (0, g), (g, g))]
            vals = [v if 0 <= v <= 9 else None for v in values]
            case.append([[n, b, g], *vals])
            products = [n*d for d in range(1, 10)]
            c = 'yes' if all(int(str(p)[0]) != g for p in products) else (
                'long' if any(p//100 == g for p in products) else 'short')
            css.append(c)
            if i == first and g == 7:
                start = len(case)-1
    assert len(case) == 2786 and css[start] == 'yes' and case[start][-1] == 7
    assert [css.count(k) for k in ('yes', 'long', 'short')] == [818, 1598, 370]
    hit = [sum(r[j+1] == r[0][2] and q == 'yes' for r, q in zip(case, css)) for j in range(3)]
    assert hit == ([189, 0, 601] if tag == 'original' else [101, 0, 600])
    name = 'expert/data/tail_'+tag
    tail = []
    if not partial or (P/(name+'.json.gz')).exists():
        t = read(name)
        ids = np.concatenate([b["ids"] for b in t["groups"]], axis=1)
        assert ids.shape == (4, 3184, 4)
        assert all(samples[i] == c[0][:2] for i, c in zip(t['columns'][398:], case))
        assert t["levels"][398:] == [c[0][-1] for c in case]
        assert np.all(ids[:, :, 0] == ids[-1, :, 0])
        assert t['branches'] == ['old', 'x', 'v', 'both']
        for j, row in enumerate(case):
            a = ids[:, j+398]
            assert row[-1] == (int(a[0, 0])-15 if 15 <= a[0, 0] <= 24 else None)
            tail.append([numeral(s) for s in a])
        paths.append(name)
    paths2 = None
    filename = "expert/data/second_"+tag
    if not partial or (P/(filename+".json.gz")).exists():
        r = read(filename)
        assert r["tag"]==tag and r["meta"]==t["meta"]
        assert r["bits"]==["X33","X34","X35","X36","X37","X38","V38","X39","V39"]
        assert r["index"]==[record["index"][i] for i in t["columns"][398:]]
        assert r["levels"]==t["levels"][398:] and r["first"]==ids[0,398:,0].tolist()
        observed = np.concatenate([np.frombuffer(base64.b64decode(g["ids"]),"<i4").reshape(512,g["n"])
                                   for g in r["groups"]],1)
        assert r["reference"]==[0,191,320,511]
        assert np.array_equal(observed[r["reference"]],ids[:,398:,1])
        # One character per predicted token. Identical 512-way responses
        # share storage. Retain non-digit tokens when counting matches.
        vocab, indices = np.unique(observed,return_inverse=True)
        assert len(vocab)<64
        names = {9:"*",198:"newline",**{j+15:str(j) for j in range(10)}}
        alphabet = np.frombuffer(b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_","u1")
        matrix = alphabet[indices.reshape(observed.shape)]
        codes, table, pointers = {}, [], []
        for block in matrix.T:
            line = block.tobytes().decode("ascii")
            if line not in codes:
                codes[line] = len(table)
                table.append(line)
            pointers.append(codes[line])
        mapping = {chr(alphabet[i]):names.get(v,f"Token {v}") for i,v in enumerate(vocab.tolist())}
        assert len(set(mapping.values()))==len(vocab)
        paths2 = dict(codes=table,offsets=pointers,tokens=mapping)
        paths.append(filename)
    suffix = 'Original' if tag == 'original' else 'Fresh'
    return dict(mode='assign', subject='An impossible digit', model='Qwen4-35B-A3B · '+suffix, paths=paths,
                note='At the equals sign, give expert 135 in block 32 and one value in block 38 their separate development averages for a requested digit. An impossible request is a digit that no multiplier from 1 to 9 can produce at the start of the answer.',
                goals=[1]*3, labels=['Expert alone', 'Lagged value alone', 'Both together'],
                ids=case, exceptions={}, correct=hit, group=css, first=start, tail=tail, second=paths2)


def upper(read, tag):
    """Compare two implementations on the same 539 equations and show the opening example."""
    paths = ["decoder/data/upper_numpy", "calculator/data/pruned_" + tag]
    obs, gpu = map(read, paths)
    assert obs["rows"] == gpu["rows"] and len(obs["rows"]) == 539
    cpu = obs["runs"][tag]
    outputs = [
        ("Ordinary model · GPU", gpu["ids"]["native"]),
        ("Four reads · GPU", gpu["ids"]["all"]),
        ("Four reads · CPU", cpu["four"]["ids"]),
    ]
    if tag == "original":
        for name, label in (
            ("all", "All 42 reads"),
            ("rest", "Other 38 reads"),
            ("without_11T", "Omit H11 at left tens"),
            ("without_11U", "Omit H11 at left units"),
            ("without_10U", "Omit H10 at left units"),
            ("without_7R", "Omit H7 at right digit"),
            ("keys", "Four reads · keys only"),
            ("values", "Four reads · values only"),
            ("recent", "Last digit sets block 16 input"),
            ("digit", "Left units averaged over tens"),
        ):
            outputs.append((label+" · CPU", cpu[name]["ids"]))

    def trim(tokens):
        return tokens[:tokens.index(198)+1] if 198 in tokens else tokens

    cases, group = [], []
    for i, pair in enumerate(obs["rows"]):
        cells = [numeral(x[i]) for _,x in outputs]
        cases.append([pair, *cells])
        same = trim(outputs[1][1][i]) == trim(outputs[2][1][i])
        group.append("diff" if not same else "correct" if cells[1]==pair[0]*pair[1] else "error")
    correct = [sum(row[j+1] == row[0][0]*row[0][1] for row in cases) for j in range(len(outputs))]
    assert correct[1:3] == ([447,445] if tag=="original" else [436,436])
    assert [group.count(s) for s in ("diff","error")] == ([7,89] if tag=="original" else [4,100])
    example = {key:numeral(v) for key,v in obs["example"][tag].items()}
    assert len(example)==16 and all(example.values())
    return dict(mode="upper",subject="Four operand reads",
                model="Qwen2.5-0.5B · "+("Original" if tag=="original" else "Fresh"),
                note="Run blocks 16–23 with the original weights. H11 reads both left digits, H10 the left units and H7 the multiplier, all in block 16. Compare the GPU calculation with an independent CPU implementation using the same input tables.",
                paths=paths, group=group, example=example, goals=[0]*len(outputs),
                labels=[k for k,_ in outputs], ids=cases, correct=correct,
                first=obs["rows"].index([34,6]), exceptions={})
