"""Recount two tests that give partial-product transfer a chance to succeed."""
import gzip
import json
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [f"generalization/data/baseline_{part}{key}.json.gz"
         for key in ("q25", "q35b") for part in ("", "text_")]
FILES += [f"decoder/data/agreement_{tag}.json.gz" for tag in ("dev", "original", "new")]
TABLES = ("baseline_main", "baseline_cross", "baseline_text",
          "agreement_summary", "agreement_depth0", "agreement_depth1")


def load(path):
    assert path in FILES
    return json.loads(gzip.decompress((ROOT/path).read_bytes()))


def find(name, *columns):
    assert name in TABLES
    rows = [[x.strip() for x in line.rstrip(" \\").split("&")]
            for line in (ROOT/"tables"/(name+".tex")).read_text().splitlines()]
    hit, = [row for row in rows if row[:len(columns)] == list(map(str, columns))]
    return hit


def crossed(key):
    src = load(f"generalization/data/baseline_{key}.json.gz")
    txt = load(f"generalization/data/baseline_text_{key}.json.gz")
    assert src["meta"] == txt["meta"]
    digit = src["meta"]["digits"]
    nl = src["meta"]["nl"]
    def tokens(n):
        return [digit[int(i)] for i in str(n)]+nl
    def hit(row, n):
        goal = tokens(n)
        return row[:len(goal)] == goal
    def high(pair):
        n,b = pair
        return [n//10,b]
    def expected(pair, product):
        n,b = pair
        return n*b + 10*(product-prod(high(pair)))
    good = {tuple(q) for q,y in zip(src["facts"],src["clean"],strict=True) if hit(y,prod(q))}
    model, first = {"q25":("2.5",16), "q35b":("9B",19)}[key]
    plan = src["panel"]
    questions = src["questions"]["ids"]
    assert questions[0] == questions[1]
    checks = src["isolated"]["ids"][0]
    assert len(plan["cells"]) == 273
    cells = []
    for ix,cal in zip(plan["cells"],plan["calibration"],strict=True):
        assert len(ix) == 8 and len(cal) == 4
        facts = [plan["questions"][i] for i in ix]
        r = [facts[j][:2] for j in (0,4)]
        g = [facts[j][2:4] for j in (0,1)]
        assert prod(r[0]) == prod(r[1]) and high(r[0]) != high(r[1])
        p = prod(g[0])
        assert p == prod(g[1]) and g[0][1] != g[1][1]
        assert facts == [a+c+high(b) for a in r for b in r for c in g]
        assert [plan["isolated"][i] for i in cal] == [high(b)+c+high(b) for b in r for c in g]
        ok = (all(tuple(q) in good for q in [high(r[0]),high(r[1]),*g])
              and all(hit(questions[0][j],prod(f[:2])) for j,f in zip(ix,facts,strict=True))
              and all(hit(checks[j],prod(plan["isolated"][j][:2])) for j in cal))
        targets = [expected(a,p) for a in r]
        assert len({x//10%10 for x in (*targets,prod(r[0]))}) == 3
        for i,a in enumerate(r):
            t = targets[i]
            replay = txt["ids"][1+t//100][txt["rows"].index(a)]
            assert replay[0] == tokens(t)[0]
            cells.append((ok, ix[i*6:i*6+2], ix[2+2*i:4+2*i], t, targets[1-i],
                          [a[0]*c[1] for c in g], hit(replay,t)))
    for name,(block,pos) in src["variants"].items():
        if not first <= block <= first+2:
            continue
        y = questions[src["names"].index(name)]
        for mode in ("All","Clean"):
            n = wins = kept = other = text = switched = row = column = shared = 0
            for ok, own, swap, t, u, mult, replay in cells:
                if mode == "Clean" and not ok:
                    continue
                n += 1
                success = all(hit(y[j],t) for j in own)
                same = all(hit(y[j],t) for j in swap)
                alt = all(hit(y[j],u) for j in swap)
                via = replay and all(y[j][0] == tokens(t)[0] for j in own)
                wins += success
                kept += success and same
                other += success and alt
                row += same
                column += alt
                text += via
                shared += success and via
                switched += all(hit(y[j],v) for j,v in zip(own,mult,strict=True))
            line = find("baseline_main", model, mode, block, pos)
            assert [int(line[j]) for j in (4,7,9)] == [n,wins,switched]
            line = find("baseline_cross", model, mode, block, pos)
            assert list(map(int,line[4:9])) == [n,row,column,kept,other]
            line = find("baseline_text", model, block, pos, mode)
            assert [int(line[j]) for j in (4,6,7,10)] == [n,text,wins,shared]
            if mode == "Clean" and pos == "RE":
                print(model,block,n,switched,wins,kept,other,shared,sep="\t")


def pair_outputs(tag):
    src = load(f"decoder/data/agreement_{tag}.json.gz")
    rows = src["rows"]
    assert src["labels"] == ["unchanged","opposite","high0","low0","high1","low1"]
    def tokens(n):
        return [15+int(i) for i in str(n)]+[198]
    assert len(rows) == (382 if tag == "dev" else 672)
    pairs = []
    for i in range(0,len(rows),2):
        n,b,d = rows[i]
        assert rows[i+1] == [n,d,b] and b < d
        pairs.append((n,b,d))
    assert len(set(pairs)) == len(pairs)
    result = {}
    for depth in range(25):
        choices = [[] for i in range(6)]
        for part in src["layers"][str(depth)]:
            y = part["ids"]
            w,rem = divmod(len(y),6)
            assert not rem
            for j,out in enumerate(choices):
                out.extend(y[j*w:j*w+w])
        assert all(len(out) == len(rows) for out in choices)
        good = set()
        for i,(n,b,d) in enumerate(rows):
            unchanged = src["base"]["ids"][9*(n-10)+b-1]
            assert choices[0][i] == unchanged
        for i,p in enumerate(pairs):
            n,b,d = p
            if [tokens(n*b),tokens(n*d)] == choices[0][2*i:2*i+2]:
                good.add(p)
        for q in (0,1):
            a,both_other = set(),set()
            c,changed = set(),set()
            for i,p in enumerate(pairs):
                n,b,d = p
                high = n - n%10 - 10*q
                rival = n - n%10 - 10*(1-q)
                def want(x):
                    return [tokens(x*d+(n-x)*b), tokens(x*b+(n-x)*d)]
                target = want(high)
                v = choices[2+2*q][2*i:2*i+2]
                w = choices[3+2*q][2*i:2*i+2]
                if v == target:
                    a.add(p)
                if w == target:
                    c.add(p)
                if v == w == want(rival):
                    both_other.add(p)
                ctrl = [tokens(n*d)[:2]+tokens(n*b)[2:],tokens(n*b)[:2]+tokens(n*d)[2:]]
                if choices[1][2*i:2*i+2] == ctrl:
                    changed.add(p)
            result[q,depth] = (good,a,c,changed,both_other)
            row = find("agreement_depth"+str(q),tag[0].upper(),depth)
            counts = [len(s) for s in (a,c,a&c,changed&good,a&good,c&good,a&c&good,both_other&good)]
            assert list(map(int,row[3:11])) == counts
    return result


def check():
    print("Model\tInput\tN\tMultiplier\tPartial\tRetained\tOther\tVia first")
    for key in ("q25","q35b"):
        crossed(key)
    results = {t:pair_outputs(t) for t in ("dev","original","new")}
    print("Layout\tSplit\tInput\tN\tA\tB\tBoth\tControl")
    for q in (0,1):
        def rank(z):
            ok,a,b,_,_ = results["dev"][q,z]
            return (len(ok&a&b),len(ok&a)+len(ok&b),-z)
        depth = max(range(25),key=rank)
        for tag,rows in results.items():
            ok,a,b,c,_ = rows[q,depth]
            counts = [len(x) for x in (ok,a&ok,b&ok,a&b&ok,c&ok)]
            row = find("agreement_summary",tag[0].upper(),q,depth,"Clean")
            assert [int(row[j]) for j in (4,8,9,10,5)] == counts
            print(tag,q,depth,*counts,sep="\t")
        for z in range(25):
            one = set.intersection(*results["original"][q,z][:3])
            two = set.intersection(*results["new"][q,z][:3])
            for n,b,d in sorted(one & two):
                x = n-n%10-10*q
                print("Both layouts",q,z,n,b,d,"->",x*d+(n-x)*b,x*b+(n-x)*d)
    print("Partial-product counts and manuscript comparisons agree.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without optimization to enable checks.")
    check()
