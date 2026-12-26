"""Three matched turn layouts with two identical newline tokens that move together."""
from chat_plan import CHAT, INSTRUCTION, SITES, TEMPLATES, DATA, ROOT, MODELS, sample, turns, layout, windows

VARIANTS = ["original","before","after"]
ENGLISH = "Answer only."
FOUR = [9,10,12,13]
# Label, input used through block 32, source of the change, expert and position.
# A missing expert means copy the entire MLP output at that position.
EXPERT = {
    "all_135":("all","plain",135,"all"),
    "all_N":("all","plain",135,"N"),
    "all_rest":("all","plain",135,"rest"),
    "two_135":("two","plain",135,"all"),
    "two_N":("two","plain",135,"N"),
    "two_rest":("two","plain",135,"rest"),
    **{"at_"+p:("two","plain",135,p) for p in ["E","U","role","P"]},
    "at_63":("two","plain",63,"N"),
    "at_86":("two","plain",86,"N"),
    "mlp_all":("two","plain",None,"all"),
    "mlp_N":("two","plain",None,"N"),
    "mlp_rest":("two","plain",None,"rest"),
    "give":("plain","two",135,"N"),
    "give_mlp":("plain","two",None,"N"),
    "lose":("two","two_skip",135,"N"),
    "save":("two_skip","two",135,"N"),
    "lose_mlp":("two","two_skip",None,"N"),
    "save_mlp":("two_skip","two",None,"N"),
    "sham":("two","two",135,"all"),
}
ANCHORS = ["plain","all","two","two_skip"]


def question(n,b,variant):
    z = INSTRUCTION+f"{n}*{b}="
    return {"original":z,"before":ENGLISH+" "+z,"after":z+" "+ENGLISH}[variant]


def coordinates(key,variant):
    r,p,_ = windows(key)
    initial = {"q35s":19,"q35m":19,"g4":20,"q4":32}[key]
    if variant=="before":
        r += 3
    if variant!="original":
        p += 3
    new = initial+(3 if variant!="original" else 0)
    assert new-3==initial if variant!="original" else new==initial
    assert new-r==(9 if variant=="after" else 6)
    return dict(R=r,E=r+1,U=new-3,role=new-1,N=new,P=p)


def items(key,variant,pairs):
    rows = turns(key,pairs)
    r = windows(key)[0]
    if key=="g4":
        j,first,last = 4,[7925,1186,236761,24181],[25685,1186,236761]
    else:
        j,first,last = 3 if key!="q4" else 16,[15666,1132,13,17308],[21134,1132,13]
    for t in rows:
        for name in ("start","target"):
            seq = t[name]
            if variant=="before":
                seq[j:j+1] = first
            if variant=="after":
                seq[r+2:r+2] = last
    p = coordinates(key,variant)
    for (n,b,d),row in zip(pairs,rows,strict=True):
        for name,x in [("start",b),("target",d)]:
            seq = row[name]
            assert len(seq)==p["P"]+1
            assert seq[p["R"]]==layout(key)[3][x]
            assert seq[p["E"]]==(236784 if key=="g4" else 28)
            assert seq[p["N"]]==seq[p["U"]]==(107 if key=="g4" else 198)
            assert seq[p["role"]]==(4368 if key=="g4" else 74455)
    return rows


def plan(key,variant):
    p = coordinates(key,variant)
    all_pos = list(range(p["E"],p["P"]+4))
    def others(*names):
        return [i for i in all_pos if i not in [p[k] for k in names]]
    single = {"all":all_pos,"empty":[],
              **{"skip_"+a:others(a) for a in ("U","N","E","role","P")},
              "neither":others("U","N"),"just_U":[p["U"]],"just_N":[p["N"]]}
    groups = []
    second = []
    if key=="q4":
        single.update({"four":all_pos,"two":all_pos,"two_skip":others("N"),"two_only":[p["N"]],
                       "two_all":all_pos,"second":[]})
        groups = ["four","two","two_skip","two_only"]
        second = ["two","two_skip","two_only","two_all","second"]
        # Each extra branch has the exact same history as its recipient.
        for a,(base,_,_,_) in EXPERT.items():
            if base=="plain":
                continue
            single[a] = single[base]
            if base in groups:
                groups.append(a)
            if base in second:
                second.append(a)
    names = ["plain","clean","target",*single]
    if key=="q4":
        names += [k for k in EXPERT if k not in single]
    assert len(names)==len(set(names))
    return dict(names=names,first=single,group=groups,second=second,sites=p,
                experts={k:list(v) for k,v in EXPERT.items()} if key=="q4" else {})
