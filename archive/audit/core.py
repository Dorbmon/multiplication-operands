"""Recount selected headline results from token IDs with only the standard library.

Use Python 3.10 or later. No downloads, model code, inferred labels or summary
files enter the calculations. Read the manuscript rows only after scoring.
"""
from argparse import ArgumentParser
import gzip
import json
from math import prod, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECENT = ("q25", "q35s", "q35m", "q35b", "g4", "q4")
WHOLE = ("sm2", "sm3", "olmo", "g41", "g42")
EXTRA = ("qa","qb")
MODELS = RECENT + WHOLE + EXTRA
EDITS = tuple(k + "_" + tag for k in ("q25", "q35s") for tag in ("original", "fresh"))
DIGIT_TRIALS = ("columns_q25","columns_q4","query_q25")
HYBRID = RECENT[:4]
CHAT = ("q35s", "q35m", "g4", "q4")
PRODUCTS = (("q25",20,"natural"), ("q35s",17,"natural"), ("q35s",19,"natural"),
            ("q35m",23,"natural"), ("q35m",23,"repeat"), ("q35b",23,"natural"), ("q35b",23,"repeat"))
TABLES = ("forecast_known", "forecast_new", "forecast_test",
          "product_ordinary", "product_controls", "product_space", "product_joint", "product_joint_controls", "product_free",
          "words_scripts", "words_shift", "upper_numpy", "units_values", "units_routes", "level_gain", "level_sweep",
          "series_repeat", "series_repeat_events", "from_weights_grid","from_weights_timing",
          "series_main", "whole_main", "series_paired", "value", "boundary", "overlap_end",
          "series_divide", "chat_summary", "chat_controls", *("chat_time_"+k for k in CHAT),
          "columns_counts", "tens_raw", "tens_eligible",
          "links_first", "rule_native_free", "q4_expert_free",
          "bridge_tests", "cache_split", "cache_aligned", "series_background")
FILES = [
    "geometry/data/grams.json", "geometry/PREDICTIONS.md", "geometry/PREDICTIONS.sha256",
    *[f"geometry/data/{k}_{p}.json.gz" for k in EXTRA for p in ("dev","heads","free")],
    *[f"recent/data/{k}_product_{t}_{j}_extra.json.gz" for k,j,t in PRODUCTS],
    *[f"recent/data/{k}_greedy_{t}_{j}.json.gz" for k,j,t in PRODUCTS],
    *[f"generalization/data/cross_words_{k}.json.gz" for k in ("q35m","q35b")],
    "decoder/data/upper_numpy.json.gz",
    *[f"calculator/data/pruned_{k}.json.gz" for k in ("original","new")],
    *[f"generalization/data/level_{k}.json.gz" for k in ("q35m","q35b")],
    *[f"recent/data/{k}_units.json.gz" for k in RECENT],
    *[f"recent/data/{k}_repeat_{p}.json.gz" for k in ("q35m","q35b") for p in ("original","extra")],
    "decoder/data/from_weights.json.gz", "links/data/first_fp32.json.gz",
    *[f"circuit/data/{f}.json.gz" for f in ("precision","boundary_fp32","specificity","paths_test")],
    *[f"recent/data/{k}_divide_{p}.json.gz" for k in HYBRID for p in ("dev", "test")],
    *[f"generalization/data/chat_{k}_{p}.json.gz" for k in CHAT for p in ("dev", "test")],
    *[f"expert/data/{study}_{tag}.json.gz" for study in DIGIT_TRIALS for tag in ("original","fresh")],
    *[f"expert/data/overlap_{k}.json.gz" for k in ("different", "shared", "donors")],
    "extension/0_mul.json", "extension/gpu_trace.json",
    "circuit/data/boundary.json.gz", "circuit/data/natural_test.json.gz",
    "links/data/first_original.json.gz", "recent/data/q4_individual.json.gz",
    *[f"digit_rule/data/edit_{k}_free.json.gz" for k in EDITS],
    *[f"recent/data/{k}_{p}.json.gz" for k in RECENT for p in ("dev", "heads", "free", "paired")],
    *[f"recent/data/{k}_cache_free.json.gz" for k in RECENT],
    *[f"generalization/data/bridge_{k}.json.gz" for k in ("q35m", "q35b")],
    *[f"whole/data/{k}_{p}.json.gz" for k in WHOLE for p in ("dev", "heads", "free")],
]


def load(path):
    if path not in FILES:
        raise ValueError(path)
    raw = (ROOT/path).read_bytes()
    return json.loads(gzip.decompress(raw) if path.endswith(".gz") else raw)


def record(key, part):
    folder = "recent" if key in RECENT else "geometry" if key in EXTRA else "whole"
    return load(f"{folder}/data/{key}_{part}.json.gz")


def tokens(answer, meta=None):
    """Include the newline. Some checkpoints have a single token per number."""
    if meta is None:
        return [15 + int(d) for d in str(answer)] + [198]
    if "answers" in meta:
        assert 100 <= answer <= 999
        ids = meta["answers"][answer - 100]
    else:
        ids = [meta["digits"][int(d)] for d in str(answer)]
    return ids + meta["nl"]


def hit(row, answer, meta=None):
    expected = tokens(answer, meta)
    return row[:len(expected)] == expected


def eligibility(pairs, ids, meta=None):
    assert all(len(v) == len(pairs) for v in ids.values())
    return [i for i, (n, b, d) in enumerate(pairs)
            if hit(ids["clean"][i], n*b, meta) and hit(ids["target"][i], n*d, meta)]


def exact(pairs, ids, labels, meta=None, raw=False):
    valid = eligibility(pairs, ids, meta)
    if raw:
        valid = range(len(pairs))
    return [len(valid)] + [sum(hit(ids[label][i], pairs[i][0]*pairs[i][2], meta)
                                for i in valid) for label in labels]


def ranks(obj):
    """Score the fixed development contrasts and break ties by mean logit gap."""
    ids, meta, pairs = obj["ids"], obj["meta"], obj["pairs"]
    valid = eligibility(pairs, ids, meta)
    assert valid and ids["identity"] == ids["reference"]

    def score(k):
        hits, margin = 0, 0.0
        for i in valid:
            n, b, d = pairs[i]
            hits += hit(ids[k][i], n*d, meta)
            logits = obj["digit_logits"][k][i]
            # The two whole-answer logit entries are the original and goal tokens.
            if len(logits) == 2:
                margin += logits[1] - logits[0]
            else:
                assert len(logits) == 10
                margin += logits[n*d//100] - logits[n*b//100]
        return hits, margin / len(valid)

    return score


def timing(key, raw):
    dev, heads, free = (record(key, part) for part in ("dev", "heads", "free"))
    meta = dev["meta"]
    assert dev["pairs"] == heads["pairs"] and len(dev["pairs"]) == 54
    assert meta == heads["meta"] == free["meta"]
    length = len(meta["layers"])
    rank = ranks(dev)
    counts = [rank(f"R{j}")[0] for j in range(length)] + [rank("reference")[0]]
    drop = max(range(length), key=lambda j: counts[j] - counts[j+1])
    site = max(range(length), key=lambda j: rank(f"v{j}"))
    recheck = ranks(heads)
    order = sorted(range(heads["heads"][site]), key=lambda h: recheck(f"h{site}_{h}"), reverse=True)
    mlp = min(range(site, length), key=lambda j: recheck(f"m{site}_{j}"))
    assert (drop, site) == (free["split"], free["site"])
    selected = free["selected"][str(site)] if "selected" in free else free["choice"]
    assert selected == {"order": order, "receiver": mlp}
    pairs = free["pairs"] if "pairs" in free else free["cases"]
    assert len(pairs) == 200
    assert set(n for n, _, _ in dev["pairs"]).isdisjoint(n for n, _, _ in pairs)
    fields = ["before", "after", "best", "pair", "rest", "v", "vM"]
    counts = exact(pairs, free["ids"], fields, meta, raw)
    return [length, drop, site, ",".join(map(str, order[:2])), mlp, *counts]


def forecasts(scans):
    """Recompute all four forecasts by repeated squaring of small Gram matrices."""
    from hashlib import sha256
    source = (ROOT/"geometry/PREDICTIONS.md").read_bytes()
    assert (ROOT/"geometry/PREDICTIONS.sha256").read_text().split()[0] == sha256(source).hexdigest()
    data = (ROOT/"geometry/data/grams.json").read_bytes()
    assert sha256(data).hexdigest() in source.decode()
    def group(gram):
        g = len(gram)
        unit = [sqrt(gram[i][i]) for i in range(g)]
        a = [[v/unit[i]/unit[j] for j,v in enumerate(row)] for i,row in enumerate(gram)]
        power = a
        for _ in range(18):
            # Gram matrices are symmetric positive semidefinite.
            # Dividing by trace keeps the powers finite.
            scale = sum(v*v for row in power for v in row)
            power = [[sum(x*y for x,y in zip(r,t))/scale for t in power] for r in power]
        top = sum(x*y for r,t in zip(a,power) for x,y in zip(r,t))
        return (top-1)/(g-1),max(abs(a[i][j]) for i in range(g) for j in range(i))
    result = {}
    for k,model in json.loads(data).items():
        length,drop,read = scans[k][:3]
        assert model["depth"] == length
        dev = record(k,"dev")
        rank = ranks(dev)
        rows = {}
        for b,r in model["blocks"].items():
            if len(r["gram"][0]) == 1:
                continue
            s,m = zip(*(group(g) for g in r["gram"]))
            rows[int(b)] = (sum(s)/len(s),max(s),max(m),-abs(3*int(b)-2*length))
        if not rows:
            continue
        wins = [max(sorted(rows),key=lambda i:rows[i][j]) for j in range(4)]
        pos = sorted(rows,key=lambda i:(-rows[i][0],i)).index(read)+1
        pick = wins[0]
        result[k] = [length,len(rows),*wins,f"{rows[pick][0]:.4f}",drop,read,pos,rank("target")[0],
                     rank("v"+str(pick))[0],rank("v"+str(read))[0]]
        if k in EXTRA:
            assert dev["forecast"] == pick and ("| "+model["checkpoint"][0]+" | "+str(pick)+" |") in source.decode()
    return result


def hybrid(key, raw):
    """Require the high and low substitutions to give opposite hybrids on one input."""
    def check(part, chosen):
        obj = record(key, "divide_"+part)
        rows, ids, meta = obj["cases"], obj["ids"], obj["meta"]
        assert ids["null"] == ids["clean"] and obj["selected"] == chosen
        masks = range(16) if chosen is None else sorted({0,3,12,15,chosen})
        assert obj["masks"] == list(masks)
        valid = eligibility(rows, ids, meta)
        if raw and part=="test":
            valid = range(len(rows))
        shared = set()
        for i, (n,b,d) in enumerate(rows):
            a,u = divmod(n,10)
            targets = [n*b, 10*a*d+u*b, 10*a*b+u*d, n*d]
            assert len({t//10%10 for t in targets})==4 and n*b%10!=n*d%10
            if len({t//100 for t in targets})==1:
                shared.add(i)
        def score(m):
            high, low, together, prefix = 0, 0, [], 0
            for i in valid:
                n,b,d = rows[i]
                hi = (n-n%10)*d+n%10*b
                lo = (n-n%10)*b+n%10*d
                x,y = ids[f"high{m}"][i],ids[f"low{m}"][i]
                h,l = hit(x,hi,meta),hit(y,lo,meta)
                high += h
                low += l
                if h and l:
                    together.append(i)
                prefix += x[:2]==tokens(hi,meta)[:2] and y[:2]==tokens(lo,meta)[:2]
            return [high, low, len(together), prefix, len(shared.intersection(valid)),
                    len(shared.intersection(together))], [rows[i] for i in together]
        results = {m:score(m) for m in masks}
        if chosen is None:
            winner = max(masks, key=lambda m:(results[m][0][2],sum(results[m][0][:2]),-m))
            return winner, len(valid), results[winner][0][2]
        full = sum(hit(ids["both"][i],rows[i][0]*rows[i][2],meta) for i in valid)
        return [len(valid),full,*results[chosen][0],results[15][0][2]], results[chosen][1]
    m,n,hits = check("dev",None)
    outcome, examples = check("test",m)
    return [format(m,"04b")[::-1],n,hits,*outcome],examples


def assistant_turn(key, raw, site):
    """Recheck the chat scans, including the end of turn and the n-gram control."""
    dev, test = (load(f"generalization/data/chat_{key}_{phase}.json.gz") for phase in ("dev","test"))
    for obj in (dev, test):
        meta, ids, logits = obj["meta"], obj["ids"], obj["digit_logits"]
        meta["nl"] = [106 if key=="g4" else 248046]
        assert meta["nl"]==[meta["turn_stop"]]
        redo = "both_inputs" if key=="q4" else "R0"
        for a,b in [("target",redo), ("reference","identity"), ("reference","pos_empty"),
                    ("reference","sham"), (f"v{site}","pos_ETPD")]:
            assert ids[a]==ids[b] and logits[a]==logits[b]
        for (n,b,d),turn in zip(obj["pairs"],obj["turns"],strict=True):
            assert turn["base"] == tokens(n*b,meta) and turn["goal"] == tokens(n*d,meta)
            q,t = turn["start"],turn["target"]
            assert [(u,v) for u,v in zip(q,t,strict=True) if u!=v]==[(meta["digits"][b],meta["digits"][d])]
    rank = ranks(dev)
    levels = range(len(dev["meta"]["layers"]))
    counts = [rank(f"R{i}")[0] for i in levels]+[rank("reference")[0]]
    drop = max(levels,key=lambda j:counts[j]-counts[j+1])
    found = max(levels,key=lambda j:rank(f"v{j}"))
    newline = {"q35s":19,"q35m":19,"g4":20,"q4":32}[key]
    for row in test["turns"]:
        assert row["start"][newline-1:newline+1]==([4368,107] if key=="g4" else [74455,198])
    fields = [f"v{site}",f"v{found}","all","pair","pos_E","pos_T","pos_P","pos_PD",
              f"pos_skip{newline}",f"pos_at{newline}"]
    if key=="q4":
        fields.extend(["R0","ngram","both_inputs","four","both"])
    scores = exact(test["pairs"],test["ids"],fields,test["meta"],raw)
    return [site,drop,found,*scores]


def matched(key, raw):
    """Require both donors to give the corresponding answer on a given recipient."""
    run = record(key, "paired")
    ids, meta = run["arms"], run["meta"]
    facts = {tuple(f): hit(v, prod(f), meta) for f, v in zip(run["facts"], run["isolated"], strict=True)}
    assert ids["identity"] == ids["clean"]
    assert len(run["cases"]) == 160 and all(len(rows) == 320 for rows in ids.values())
    total = [0] * 10
    examples = []
    for i, case in enumerate(run["cases"]):
        n, b = case["base"]
        x, y = case["donors"]
        assert prod(x) == prod(y) and x[1] != y[1] and case["local"] == [n//10, b]
        partial = 10 * prod(x) + (n%10)*b
        assert case["partial"] == partial
        multipliers = [n*x[1], n*y[1]]
        assert len({n*b, partial, *multipliers}) == 4

        def both(label, targets):
            return all(hit(ids[label][2*i+j], t, meta) for j, t in enumerate(targets))

        if not raw and not (both("clean", [n*b]*2) and all(facts[tuple(f)]
                                                          for f in (x, y, case["local"]))):
            continue
        p = both("after", [partial]*2)
        if p:
            examples.append((n, b, x, y, partial))
        votes = [1, both("before", multipliers), both("after", multipliers), p,
                 *(both(k, multipliers) for k in ("delay", "restore", "rescue", "edge", "donor"))]
        votes.append(votes[6] and not votes[4] and not votes[7])
        total = [a+b for a, b in zip(total, votes, strict=True)]
    return total, examples


def original_boundary(raw):
    """The original paired run had an additional reference and a separate eligibility rule."""
    a, trace = load("extension/0_mul.json"), load("extension/gpu_trace.json")
    run = load("circuit/data/boundary.json.gz")
    assert a["cases"] == run["cases"]
    ids = run["arms"]
    facts = {tuple(x): hit(y["ids"], prod(x)) for x, y in zip(a["facts"], a["clean"], strict=True)}
    labels = ["15", "16", "delayA", "delayA_v7", "delayA_v8", "delayA_v78"]
    counts = [0] * (1+len(labels))
    for i, case in enumerate(run["cases"]):
        n, b = case["base"]
        valid = all(facts[tuple(f)] for f in (case["base"], case["local"], *case["donors"]))
        for j in (2*i, 2*i+1):
            for name in ("sham", "matched"):
                valid &= hit(a[name][j]["ids"], n*b)
            for k, name in enumerate(("base", "local")):
                valid &= hit(trace["clean"][k][j]["ids"], prod(case[name]))
            assert ids["clean"][j] == trace["clean"][0][j]["ids"]
        if valid or raw:
            counts[0] += 1
            for k, label in enumerate(labels, 1):
                counts[k] += all(hit(ids[label][2*i+j], n*d)
                                 for j, (_, d) in enumerate(case["donors"]))
    return counts


def shared_first(key, raw):
    """Use exactly the contrasts with a common hundreds digit and two different later digits."""
    o = record(key, "cache_free")
    meta, rows, ids = o["meta"], o["pairs"], o["ids"]
    assert meta == record(key, "dev")["meta"]
    universe = [[n,b,d] for n in range(10,100) for b in range(1,10) for d in range(1,10)
                if n//10 not in (2,5,8) and n*b//100 == n*d//100 > 0
                and n*b//10 != n*d//10 and n*b%10 != n*d%10
                and (67,5) not in ((n,b),(n,d))]
    assert rows == universe and len(rows) == 300
    assert ids["clean"] == ids["identity"]
    assert all(y[0] == z[0] for k, arm in ids.items() if k != "target"
               for y,z in zip(arm,ids["clean"],strict=True))
    nE = o["read"]+1
    assert o["plans"]["split"] == {"R":list(range(nE)), "E":list(range(nE,len(meta["layers"])))}
    assert o["plans"]["E_late"] == {"E":o["plans"]["split"]["E"]}
    assert o["plans"]["R_early"] == {"R":o["plans"]["split"]["R"]}
    keep = range(300) if raw else eligibility(rows,ids,meta)
    def successes(k):
        return {i for i in keep if hit(ids[k][i],rows[i][0]*rows[i][2],meta)}
    early, late, split = map(successes, ("R_early","E_late","split"))
    gain = split - early - late
    loss = (early | late) - split
    def paired(indices):
        cases = {tuple(rows[i]) for i in indices}
        return sum((n,d,b) in cases for n,b,d in cases if b < d)
    unit = [0,0,0]
    for i in split:
        n,b,d = rows[i]
        z = ids["E_late"][i]
        if z[:2] == tokens(n*d,meta)[:2]:
            unit[0] += 1
            unit[1] += z[2] == tokens(n*b,meta)[2]
            unit[2] += z[2] == tokens(n*d,meta)[2]
    return [len(keep),len(early),len(late),len(split),len(gain),len(loss),
            paired(keep),paired(split),paired(gain),*unit]


def cross_model(key, raw):
    d = load(f"generalization/data/bridge_{key}.json.gz")
    orig = record(key, "free")
    assert d["meta"] == orig["meta"] and d["rows"] == orig["pairs"] and d["key"] == key
    ids = {k: [row for part in d["results"] for row in part[k]["ids"]]
           for k in d["results"][0]}
    assert ids["sham"] == ids["identity"] == ids["reference"]
    assert ids["actual"] == ids["replay"]
    arms = ["native_full", "raw_full", "center_full", "wrong_full", "span_full", "rest_full",
            "raw_pair", "center_both"]
    return exact(d["rows"],ids,arms,d["meta"],raw)


def scale(key, raw):
    d = load(f"generalization/data/level_{key}.json.gz")
    free = record(key, "free")
    assert d["rows"] == free["pairs"] and d["meta"] == free["meta"] and d["key"] == key
    ids = {arm: [z for q in d["results"] for z in q[arm]["ids"]]
           for arm in d["results"][0]}
    assert ids["reference"] == ids["sham"] == ids["identity"]
    assert ids["x100"] == ids["local"] and ids["actual"] == ids["replay"]
    return exact(d["rows"], ids, ["local","L","D","MLD","shift_MLD","x200","x400"], d["meta"], raw)


def units(key, raw):
    d = record(key, "units")
    meta, pairs = d["meta"], d["rows"]
    other = record(key,"cache_free")
    assert meta == other["meta"] and pairs == other["pairs"] and other["read"] == d["site"]
    assert len(d["arms"]) == len(set(d["arms"])) == 24
    ids = {arm: [r for p in d["parts"] for r in p["ids"][j]] for j,arm in enumerate(d["arms"])}
    assert ids["copy_late"] == ids["sham"] == ids["late"]
    assert ids["sham_direct"] == ids["direct"] and ids["copy_split"] == ids["split"]
    eligible = eligibility(pairs,ids,meta)
    valid = range(len(pairs)) if raw else eligible
    requested = [tokens(n*d,meta) for n,_,d in pairs]
    baseline = [tokens(n*b,meta) for n,b,_ in pairs]
    chosen = [i for i in valid if ids["split"][i]==requested[i]
              and ids["late"][i][:2]==requested[i][:2]]
    old = [i for i in chosen if ids["late"][i][2]==baseline[i][2]]
    arms = ("late","relay","direct","split","only","omit","add_first","add_second","add_pair","back_pair")
    assert all(ids[k][i][:2] == requested[i][:2] for i in chosen for k in arms)
    def count(indices):
        return [len(indices)]+[sum(ids[k][i][2]==requested[i][2] for i in indices) for k in arms]
    return dict(matched=count(chosen),old=count(old),all=count(range(len(pairs))))


def upper(tag):
    gpu = load(f"calculator/data/pruned_{tag}.json.gz")
    cpu = load("decoder/data/upper_numpy.json.gz")
    rows = [[n,b] for n in range(10,100) for b in range(1,10)
            if n//10 not in (2,5,8) and (n,b)!=(67,5)]
    assert rows == gpu["rows"] == cpu["rows"] and gpu["reads"]==[[11],[10,11],[7]]
    assert cpu["revision"]==gpu["meta"]["revision"]
    a,b = gpu["ids"]["all"],cpu["runs"][tag]["four"]["ids"]
    def stop(z):
        return z[:z.index(198)+1] if 198 in z else z
    good = {i for i, (n,m) in enumerate(rows) if hit(a[i],n*m)}
    alt = {i for i, (n,m) in enumerate(rows) if hit(b[i],n*m)}
    same = {i for i,(s,t) in enumerate(zip(a,b,strict=True)) if stop(s)==stop(t)}
    assert same & good == same & alt == good & alt
    return [len(rows),len(good),len(alt),len(same),len(same-good),len(alt-good),len(good-alt)]


def rectangle(key, phase, raw):
    obj = record(key, "repeat_"+phase)
    cases, ids, meta = obj["cases"],obj["ids"],obj["meta"]
    assert len(cases) == {"original":200,"extra":918}[phase] and obj["sites"]==[19,23]
    assert ids["sham"]==ids["B"]
    arms = ["B","X","Y","J","first","last","full","L","Y2"]
    correct = {k:set() for k in arms}
    for i,(n,b,m,d) in enumerate(cases):
        goals = [n*b,m*b,n*d,m*d]
        assert all(len(set(pos))==4 for pos in zip(*(str(k) for k in goals),strict=True))
        for k,v in zip(arms,goals+[m*d]*3+[m*b,n*d],strict=True):
            if hit(ids[k][i],v,meta):
                correct[k].add(i)
    keep = set(range(len(cases))) if raw else set.intersection(*(correct[k] for k in "BXYJ"))
    return [len(keep),*[len(correct[k]&keep) for k in arms[4:]],
            len(keep&correct["full"]&correct["L"]&correct["Y2"])]


def words(key, raw):
    d = load(f"generalization/data/cross_words_{key}.json.gz")
    free = record(key, "free")
    pairs, meta = d["rows"], d["meta"]
    assert pairs==free["pairs"] and meta==free["meta"] and d["blocks"]==[19,23]
    cols = d["controls"]+d["arms"]
    ids = dict(zip(cols,d["ids"],strict=True))
    assert ids["base"]==ids["sham"] and len(cols)==len(ids)
    vals = dict(zip(d["arms"],d["bank"],strict=True))
    for base, shifted in zip(vals["scaled_word"],vals["offset"],strict=True):
        assert len(base)==9 and base[1:]+base[:1]==shifted
    valid = range(len(pairs)) if raw else eligibility(pairs, dict(ids,clean=ids["base"]),meta)
    out = [len(valid)]
    for k in ("direct_word","scaled_word","direct_letter","offset"):
        out.append(sum(hit(ids[k][i],pairs[i][0]*pairs[i][2],meta) for i in valid))
    for group in ("All","Changed","Two digits"):
        ncase = correct = 0
        for i in valid:
            n,b,digit = pairs[i]
            shifted = digit%9+1
            if (group=="Changed" and b==shifted) or (group=="Two digits" and shifted!=1):
                continue
            ncase += 1
            correct += hit(ids["offset"][i],n*shifted,meta)
        if group=="All":
            assert ncase==len(valid)
        else:
            out.append(ncase)
        out.append(correct)
    return out


def interaction(key, layer, mode, greedy, raw):
    tag = ("greedy" if greedy else "product")+"_"+mode+"_"+str(layer)
    d = record(key,tag if greedy else tag+"_extra")
    pairs, ids, meta = d["cases"],d["ids"],d["meta"]
    assert len(pairs)==(200 if greedy else 918) and d["receiver"]==layer and d["mode"]==mode
    if not greedy:
        assert d["phase"]=="extra" and ids["same"]==ids["J"]
    if mode=="repeat":
        ref = record(key,"repeat_"+("original" if greedy else "extra"))
        assert ref["cases"]==pairs and ref["meta"]==meta
    else:
        assert ids["J"]==ids["goal"]
    arms = ["J","sum","mixed","no_c","matched"]
    if not greedy:
        arms.extend(["noise","sum_noise","sum_matched","sum_digit","sum_other"])
    hits = [0 for _ in arms]
    size = 0
    for j,(n,b,m,a) in enumerate(pairs):
        y = [n*b,m*b,n*a,m*a]
        assert all(len(set(z))==4 for z in zip(*(str(x) for x in y),strict=True))
        if not raw and not all(hit(ids[k][j],x,meta) for k,x in zip(("base","X","Y","goal"),y,strict=True)):
            continue
        size += 1
        for t,k in enumerate(arms):
            hits[t] += hit(ids[k][j],m*a,meta)
    return [size,*hits]


def natural(raw):
    h = load("circuit/data/natural_test.json.gz")
    m = load("links/data/first_original.json.gz")
    triples = [[n, b, d] for n in range(10, 100) if n//10 not in (2, 5, 8)
               for b in range(1, 10) for d in range(1, 10) if b != d and min(n*b, n*d) >= 100
               and (67, 5) not in ((n, b), (n, d))]
    assert triples == h["pairs"] == m["pairs"]
    head, upstream = h["arms"], m["ids"]
    for a, b in [("clean", "clean"), ("target", "target"), ("78", "native_pair")]:
        assert head[a] == upstream[b]
    return exact(triples, {**head, **upstream},
                 ["7", "8", "78", "other", "all", "M0", "stop7", "stop8", "stop_both"], raw=raw)


def predict(tag, raw):
    d = load(f"digit_rule/data/edit_{tag}_free.json.gz")
    ids = {k: [row for part in d["parts"] for row in part["ids"][j]]
           for j, k in enumerate(d["arms"])}
    assert ids["sham"] == ids["clean"]
    names = ["read", "later", "predict_estimate128", "predict_additive128", "predict_adjusted128"]
    return exact(d["cases"], ids, names, d["meta"], raw)


def expert(raw):
    d = load("recent/data/q4_individual.json.gz")
    ids = {k: [row for part in d["parts"] for row in part["ids"][k]]
           for k in d["parts"][0]["ids"]}
    assert ids["both_sham"] == ids["clean"]
    labels = ["both_"+k for k in ("read", "hold_e", "hold_later", "hold_63", "hold_86", "insert_135")]
    return exact(d["cases"], ids, labels, d["meta"], raw)


def prefixes(raw):
    """Score predictions only through the first wrong token on a target history."""
    out = {}
    for tag, label in (("different","Change"), ("shared","Same"), ("donors","Matched")):
        obj = load(f"expert/data/overlap_{tag}.json.gz")
        assert obj["study"] == tag
        meta = obj["meta"]
        ids = {key: [row for part in obj["parts"] for row in part["ids"][j]]
               for j,key in enumerate(obj["names"])}
        assert all(len(rows)==len(obj["cases"]) for rows in ids.values())
        for arm in ["plain", "edited", *obj["spec"]]:
            scores = [0]*7
            for i, case in enumerate(obj["cases"]):
                n,b,d = case["row"]
                src, dst = tokens(n*b, meta), tokens(n*d, meta)
                assert len(src) == len(dst) == 4 and (src[0]==dst[0]) == (tag!="different")
                if tag!="different":
                    assert src[1]!=dst[1] and src[2]!=dst[2]
                ok = ids["native"][i] == src and ids["target"][i] == dst
                for code, (m,e) in case["donors"].items():
                    y = tokens(m*e, meta)
                    assert y[0]==src[0] and y[1]!=src[1] and y[2]!=src[2]
                    assert 4*(e==d)+2*(y[1]==dst[1])+(y[2]==dst[2])==int(code)
                    ok &= ids[code][i] == y
                if not ok and not raw:
                    continue
                z = ids[arm][i]
                keep = z==dst and ids["edited"][i]==dst
                flags = [True,z[0]==dst[0],z[:2]==dst[:2],z[:2]==src[:2],z[:3]==dst[:3],z==dst,keep]
                scores = [a+b for a,b in zip(scores,flags,strict=True)]
            if tag=="different":
                scores[3] = None  # The second prediction would follow the wrong first token.
            out[label+" "+arm.replace("_"," ").title()] = scores
    return out


def four_outputs(study,tag,raw):
    """Score four strings from the six input integers."""
    obj = load(f"expert/data/{study}_{tag}.json.gz")
    ids = {k:[z for p in obj["parts"] for z in p["ids"][j]] for j,k in enumerate(obj["names"])}
    rows = obj["inputs"] if study.startswith("query") else obj["rows"]
    assert len(rows)==147 and all(len(v)==len(rows) for v in ids.values())
    assert ids["n"]==ids["sham_b"] and ids["edited"]==ids["sham_d"]
    order = ("mb","md","rb","rd")
    out = {name[:-3]:[0]*5 for name in ids if name.endswith("_mb")}
    for i,(n,b,d,m,r,e) in enumerate(rows):
        ref = dict(n=n*b,target=n*d,m=m*e,r=r*e,edited=n*d)
        assert b<d and m<r and m%10==r%10 and e not in (b,d)
        assert len({y//100 for y in ref.values()})==1 and len({y//10 for y in ref.values()})==4
        assert len({y%10 for y in ref.values()})==3
        if not raw and any(not hit(ids[k][i],p,obj["meta"]) for k,p in ref.items()):
            continue
        goals = [u*e-(u*e)%10+(n*v)%10 for u in (m,r) for v in (b,d)]
        assert len(set(goals))==4
        assert not set(goals) & {x*y for x in (n,m,r) for y in range(1,10)}
        for name in out:
            events = [hit(ids[name+"_"+key][i],q,obj["meta"]) for key,q in zip(order,goals,strict=True)]
            out[name] = [x+y for x,y in zip(out[name],
                         [1,sum(events[::2]),sum(events[1::2]),sum(events),all(events)],strict=True)]
    return out


def full_replay():
    """Check all 154,640 token decisions against the two GPU references."""
    cpu=load("decoder/data/from_weights.json.gz")
    fp=load("circuit/data/precision.json.gz")
    natural_run=load("circuit/data/natural_test.json.gz")
    paths=load("circuit/data/paths_test.json.gz")
    first=load("links/data/first_original.json.gz")
    first32=load("links/data/first_fp32.json.gz")
    late=load("circuit/data/specificity.json.gz")
    paired=load("circuit/data/boundary.json.gz")
    paired32=load("circuit/data/boundary_fp32.json.gz")
    cases=paired["cases"]
    assert paired32["cases"]==cases
    assert cpu["timing"]["cases"]==[{k:c[k] for k in ("base","local","donors")} for c in cases]
    pairs=cpu["grid"]["pairs"]
    for ref in (fp,natural_run,paths,first,first32,late):
        assert ref["pairs"]==pairs and ref["meta"]["revision"]==cpu["meta"]["revision"]
    rows=["clean","target","7","8","78","other","post16","post16_later78",
          "M0","M0_block","block","only","direct","subtract"]
    times=["clean","15","restore7","restore8","restore78","delayA","recoverA",
           "A","delay16","recover16","16"]
    result={"grid":[],"timing":[]}
    for kind,names in (("grid",rows),("timing",times)):
        for label in names:
            ids=cpu[kind][label]["ids"]
            if kind=="timing":
                tag={"recoverA":"delayA_v78","recover16":"delay16_v78",
                     **{"restore"+h:"restore_"+h+"_all" for h in ("7","8","78")}}.get(label,label)
                f32=paired32["arms"][label]
                b16=paired["arms"][tag]
                goals=[c["base"][0]*d for c in cases for _,d in c["donors"]]
            else:
                goals=[n*(b if label=="clean" else d) for n,b,d in pairs]
                if label in ("M0","M0_block"):
                    tag="M0" if label=="M0" else "stop_both"
                    f32=first32["ids"][tag]
                    b16=first["ids"][tag]
                else:
                    f32=fp["arms"][label]
                    reference=late if label.startswith("post16") else (
                        paths if label in ("block","only","direct","subtract") else natural_run)
                    b16=reference["arms"][label]
            counts=[]
            for values in (ids,f32,b16):
                ok=[hit(v,g) for v,g in zip(values,goals,strict=True)]
                counts.append(sum(a and b for a,b in zip(ok[::2],ok[1::2],strict=True))
                              if kind=="timing" else sum(ok))
            same=[]
            errors=[]
            for ref in (f32,b16):
                shared=[a==b[:4] for a,b in zip(ids,ref,strict=True)]
                same.append(sum(shared))
                errors.append(sum(x and not hit(y,g) for x,y,g in zip(shared,ids,goals,strict=True)))
            result[kind].append(counts+same+errors)
    return result


def collect(raw=False):
    matched_counts, examples = {}, {}
    for k in RECENT:
        matched_counts[k], examples[k] = matched(k, raw)
    scans = {k: timing(k, raw) for k in MODELS}
    hybrids = {k: hybrid(k, raw) for k in HYBRID}
    return {
        "denominator": "unfiltered" if raw else "eligible",
        "from_weights": full_replay(),
        "timing": scans,
        "forecasts": forecasts(scans),
        "hybrid": {k:r[0] for k,r in hybrids.items()},
        "hybrid_examples": {k:r[1] for k,r in hybrids.items()},
        "chat": {k:assistant_turn(k,raw,scans[k][2]) for k in CHAT},
        "shared_first": {k: shared_first(k, raw) for k in RECENT},
        "cross_model": {k: cross_model(k, raw) for k in ("q35m","q35b")},
        "scale": {k: scale(k,raw) for k in ("q35m","q35b")},
        "interaction": {f"{k}_{j}_{t}": interaction(k,j,t,False,raw) for k,j,t in PRODUCTS},
        "free_interaction": {f"{k}_{j}_{t}": interaction(k,j,t,True,raw) for k,j,t in PRODUCTS},
        "words": {k: words(k,raw) for k in ("q35m","q35b")},
        "units": {k: units(k,raw) for k in RECENT},
        "upper": {tag: upper(tag) for tag in ("original","new")},
        "rectangles": {k+"_"+p: rectangle(k,p,raw) for k in ("q35m","q35b") for p in ("original","extra")},
        "matched": matched_counts,
        "partial_after": examples,
        "original_boundary": original_boundary(raw),
        "natural": natural(raw),
        "prediction": {k: predict(k, raw) for k in EDITS},
        "expert": expert(raw),
        "prefixes": prefixes(raw),
        "four": {study+"_"+t:four_outputs(study,t,raw) for study in DIGIT_TRIALS for t in ("original","fresh")}
    }


def compare_rows(scores):
    """Compare selected numerical columns only after computing all answers."""
    assert scores["denominator"] == "eligible"

    def table(name):
        assert name in TABLES
        rows = (ROOT/"tables"/(name+".tex")).read_text().splitlines()
        return [[v.strip() for v in row.strip().removesuffix(r"\\").split("&")] for row in rows]

    for kind in ("grid","timing"):
        for values,row in zip(scores["from_weights"][kind],table("from_weights_"+kind),strict=True):
            assert list(map(int,row[1:4]+row[7:]))==values
    for row,k in zip(table("series_divide"),HYBRID,strict=True):
        assert [row[1],*map(int,row[2:])]==scores["hybrid"][k]
    for j,k in enumerate(CHAT):
        dev,test = table("chat_summary")[2*j:2*j+2]
        assert dev[0]==test[0] and dev[1]=="Dev." and test[1]=="Test"
        controls = {r[1]:r[6] for r in table("chat_controls") if r[0]==test[0]}
        qs = {r[1]:r[6] for r in table("chat_time_"+k)}
        t = {"q35s":"19","q35m":"19","g4":"20","q4":"32"}[k]
        totals = [*dev[9:12],test[8],*test[12:15],controls["pair"],qs["E"],qs["T"],qs["P"],qs["PD"],
                  qs["skip"+t],qs["at"+t]]
        if k=="q4":
            totals.extend(controls[a] for a in ("R0","ngram","inputs","four","both"))
        assert list(map(int,totals))==scores["chat"][k],(k,totals,scores["chat"][k])
    for name, models, key in [("series_main", RECENT, "timing"), ("whole_main", WHOLE, "timing"),
                              ("series_paired", RECENT, "matched")]:
        for row, k in zip(table(name), models, strict=True):
            counts = scores[key][k]
            if key == "matched":
                counts = counts[:7]
            assert row[1:] == list(map(str, counts)), (name, k, row, counts)
    for k,row in zip(RECENT, table("series_background"), strict=True):
        m = scores["matched"][k]
        assert list(map(int, row[3:8])) == [m[8],m[7],m[4],m[6],m[9]]
    for k,row in zip(MODELS,table("forecast_known")+table("forecast_new"),strict=True):
        if k in scores["forecasts"]:
            assert row[1:] == list(map(str,scores["forecasts"][k])),(k,row,scores["forecasts"][k])
        else:
            assert row[2]=="0" and row[3:8]==["--"]*5
    for k,row in zip(EXTRA,table("forecast_test")[::3],strict=True):
        timing_row=scores["timing"][k]
        assert row[1:5]==[str(timing_row[2]),*timing_row[3].split(","),str(timing_row[4])]
        assert list(map(int,[row[j] for j in (6,7,8,11,13,14,10,15)]))==timing_row[5:]
    for k, s, a in zip(RECENT,table("cache_split"),table("cache_aligned"),strict=True):
        assert list(map(int, s[1:7]+s[8:11]+a[3:6])) == scores["shared_first"][k]
    for k, tag in (("q35m","4B"), ("q35b","9B")):
        rows = {z[3]:z for z in table("bridge_tests") if z[:2]==[tag,"All"]}
        observed = [rows["Raw"][2]]+[rows[h][5] for h in
                    ("Native","Raw","Centered","Offset","Span","Complement")]
        observed.extend([rows["Raw"][7],rows["Centered"][11]])
        assert list(map(int, observed)) == scores["cross_model"][k]
        gain = [row for row in table("level_gain") if row[0]==tag]
        sweep = {row[1]:row for row in table("level_sweep") if row[0]==tag}
        assert list(map(int,[gain[0][4],gain[0][8],gain[1][4],gain[3][8],gain[4][8],
                             sweep["2"][3],sweep["4"][3]])) == scores["scale"][k][1:]
        assert scores["scale"][k][0]==scores["cross_model"][k][0]
        if k in scores["words"]:
            w = {r[1]:r for r in table("words_scripts") if r[0]==tag}
            d = {r[1]:r for r in table("words_shift") if r[0]==tag}
            assert list(map(int, [w["English"][2], w["English"][6], w["English"][10],
                                   w["Letters"][6], *d["All"][-2:], d["Changed"][2],
                                   d["Changed"][-1],d["Two digits"][2],d["Two digits"][-1]])) == scores["words"][k]
    def extra(name):
        return [r for r in table(name) if r[2]=="918"]
    ordinary = iter(zip(extra("product_ordinary"),extra("product_controls"),extra("product_space"),strict=True))
    joint = iter(zip(table("product_joint")[1::2],table("product_joint_controls")[1::2],strict=True))
    for key,counts in scores["interaction"].items():
        if key.endswith("_natural"):
            a,b,c = next(ordinary)
            assert a[:4]==b[:4]==c[:4] and a[1]==key.split("_")[1]
            values = [a[3],a[3],a[4],a[5],a[7],b[5],b[6],b[9],b[11],c[7],c[8]]
        else:
            a,b = next(joint)
            assert a[:3]==b[:3] and a[1]=="918"
            values = [*a[2:9],b[3],b[5],b[7],b[8]]
        assert list(map(int,values))==counts,(key,values,counts)
    assert not list(ordinary) and not list(joint)
    for x,(k,counts) in zip(table("product_free"),scores["free_interaction"].items(),strict=True):
        assert k.endswith("_"+x[1]+"_"+x[2]) and list(map(int,x[3:9]))==counts
    for k,j in (("original",1),("new",-1)):
        assert [539]+list(map(int,table("upper_numpy")[j][1:7])) == scores["upper"][k]
    for index,key in enumerate(RECENT):
        result = scores["units"][key]
        for tag,j in (("matched",0),("old",1)):
            r = table("units_routes")[2*index+j]
            v = table("units_values")[3*index+1+j]
            assert r[1].lower()==v[1].lower()==tag and r[2]==v[2]
            assert list(map(int,[r[2],*r[4:8],*r[12:14],*v[4:7],v[11]]))==result[tag]
        v = table("units_values")[3*index]
        assert list(map(int,v[4:7]))==result["all"][7:10]
    for x,y,counts in zip(table("series_repeat"),table("series_repeat_events"),
                          scores["rectangles"].values(),strict=True):
        assert x[0]==y[0] and x[2]==y[1]
        assert list(map(int,[x[2],x[3],x[4],x[11],y[3],y[5],y[7]])) == counts
    values, first, boundary = table("value"), table("links_first"), table("boundary")
    assert scores["natural"][1:] == [int(row[1]) for row in values[:5]] + [
        int(first[i][1]) for i in (0, 9, 10, 11)]
    assert scores["original_boundary"][1:] == [int(boundary[i][1]) for i in (0, 14, 7, 8, 9, 10)]
    pred = {row[0]: row[1:] for row in table("rule_native_free")}
    for j, k in enumerate(EDITS):
        assert scores["prediction"][k] == [int(pred["Eligible"][4*j])] + [
            int(pred[name][4*j+1]) for name in ("Read", "Later", "P128 full", "P128 add", "P128 size")]
    exp = {row[0]: int(row[10]) for row in table("q4_expert_free")}
    assert scores["expert"][1:] == [exp[k] for k in (
        "Value edit", "Hold 135 at E", "Hold 135 later", "Hold 63", "Hold 86", "Give 135")]
    rows = {" ".join(r[:2]): [int(x) if x!="--" else None for x in r[3:4]+r[5:11]]
            for r in table("overlap_end")}
    assert scores["prefixes"] == rows
    for key,selected in scores["four"].items():
        study,tag = key.rsplit("_",1)
        short = "O" if tag=="original" else "F"
        for label,answers in [("Read",selected),("Raw",four_outputs(study,tag,True))]:
            if study.startswith("columns"):
                model = "Qwen4" if "_q4_" in key else "Qwen2.5"
                expected = {r[3].lower():[int(r[i]) for i in (4,8,12)] for r in table("columns_counts")
                            if r[:3]==[model,short,label]}
                assert {k:[v[0],v[3],v[4]] for k,v in answers.items()}==expected
            elif label=="Read":
                expected = {r[1]:list(map(int,r[7:12])) for r in table("tens_eligible") if r[0]==short}
                assert answers==expected
            else:
                expected = {r[1]:[147]+[int(r[i]) for i in (3,4,5,8)] for r in table("tens_raw") if r[0]==short}
                assert answers==expected


def report(data):
    def section(title, labels, scores):
        print("\n"+title)
        print("model", labels, sep="\t")
        for model, row in scores.items():
            print(model, *row, sep="\t")

    print("Whole answers require newline or the chat turn end. Units rows score one digit. Test denominators are " + data["denominator"] + ".")
    section("Layer selection and free substitutions", "L\tDrop\tRead\tHeads\tMLP\tN\tPre\tPost\tBest\tPair\tRest\tAll\tClamp", data["timing"])
    section("Two multipliers on one input","Rule\tDev N\tBoth\tTest N\tFull\tHigh\tLow\tBoth\tPrefix\tSame N\tBoth\t1111",data["hybrid"])
    section("Assistant turns", "Plain\tDrop\tRead\tN\tPlain\tRead\tAll\tPair\tE\tT\tP\tPD\tSkip NL\tAt NL",
            {k:v[:14] for k,v in data["chat"].items()})
    if "q4" in data["chat"]:
        section("Additional Qwen4 chat controls","Embedding\tN-gram\tInputs\tFour\tTwo sites",
                {"q4":data["chat"]["q4"][14:]})
    section("Two donors per recipient", "N\tPre M\tPost M\tPost P\tDelay M\tStop M\tRescue M\tValue\tDonor\tOnly", data["matched"])
    print("Post P cases")
    for k, rows in data["partial_after"].items():
        for n, b, (a, c), (r, e), p in rows:
            print(f"{k}\t{n} x {b}\t{a} x {c} and {r} x {e}\tboth -> {p}")
    section("Same first digit", "N\tEarly\tLate\tBoth\tGain\tLost\tPairs\tBoth 2\tGain 2\tMatch\tOld\tNew", data["shared_first"])
    section("Cross-model values by recipient", "N\tLocal\tRaw\tAdjust\tOffset\tSpan\tRest\tPair\tTwo", data["cross_model"])
    section("Independent CPU replay, all trials","Sequences\tFloat32 match\tBfloat16 match",
            {k:[len(rows)*size,sum(row[3] for row in rows),sum(row[4] for row in rows)]
             for k,size in (("grid",2510),("timing",320)) for rows in [data["from_weights"][k]]})
    section("Cross-model scale", "N\tLocal\tLength\tDirection\tRaw\tOffset\t2x\t4x", data["scale"])
    section("English words by recipient", "N\tRaw\tAdjust\tA-I\tOffset\tNew\tDiff N\tHit\tShort N\tHit", data["words"])
    section("Mixed term on 918 requests", "N\\tJoint\\tAdd\\tMix\\tNo C\\tSize\\tNoise\\tAdd noise\\tScale\\tDigit\\tRest",data["interaction"])
    section("Mixed term on the 200 free runs", "N\\tJoint\\tAdd\\tMix\\tNo C\\tSize",data["free_interaction"])
    section("Joint replacement", "N\t19\t23\tBoth\tLeft\tRight\tTriple", data["rectangles"])
    section("Four reads in the upper blocks", "N\tGPU\tCPU\tSame\tErrors\tGain\tLoss", data["upper"])
    for group in ("all","matched","old"):
        section("Correct units on "+group+" prefixes",
                "N\tLate\tRelay\tDirect\tSplit\tOnly\tOmit\tHead 1\tHead 2\tPair\tUndo",
                {k:v[group] for k,v in data["units"].items()})
    section("Original timing test", "N\tPost15\tPost16\tDelay\t+H7\t+H8\t+Pair", {"q25":data["original_boundary"]})
    section("Right value and first MLP", "N\tH7\tH8\tPair\tRest\tAll\tM0\tStop7\tStop8\tStop78", {"q25":data["natural"]})
    section("128 channels", "N\tRead\tLater\tPredict\tAdd\tScale", data["prediction"])
    section("Expert controls", "N\tRead\tHold E\tLater\tHold 63\tHold 86\tGive 135", {"q4":data["expert"]})
    section("Qwen4 prefix controls", "N\tFirst\tTwo\tOriginal two\tThree\tExact\tKept", data["prefixes"])
    for phase,scores in data["four"].items():
        section("Two digit sources · "+phase,"Groups\tb\td\tExact\tAll four",scores)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw", action="store_true", help="Include all test rows. Keep development selection fixed.")
    parser.add_argument("--json", action="store_true", help="Print the same counts in JSON.")
    args = parser.parse_args()
    out = collect(args.raw)
    if not args.raw:
        compare_rows(out)
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        report(out)
        if not args.raw:
            print("\nThe checked counts agree with the manuscript rows.")
