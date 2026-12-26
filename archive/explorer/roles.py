"""Small interactive panels. Parse complete generations and prefix tests separately."""
from pathlib import Path

import numpy as np

from extra import numeral


def packed(title,model,path,rows,endpoints,targets,labels,answers,note,mode,first=None):
    """Clean controls are stored in full only when the model missed an endpoint."""
    keep = [all(k==v for k,v in zip(seq,y,strict=True)) for seq,y in zip(endpoints,targets,strict=True)]
    good = [sum(t[-1]==line[k] and ok for t,line,ok in zip(targets,answers,keep,strict=True)) for k in range(len(labels))]
    chosen = [j for j,(ok,vals,t) in enumerate(zip(keep,answers,targets)) if ok and vals[0]==t[-1]]
    ii = first if first is not None else chosen[0] if chosen else 0
    return dict(subject=title,model=model,paths=[path],ids=[[t,*line] for t,line in zip(rows,answers,strict=True)],
                labels=labels,goals=[len(targets[0])-1]*len(labels),note=note,correct=good,first=ii,mode=mode,
                exceptions={str(j):v for j,v in enumerate(endpoints) if not keep[j]})


def notation(read,k,model):
    path = "generalization/data/notation_"+k
    obs = read(path)
    desc = {"ascii":"Digits","full":"Full width","word":"English","han":"Chinese",
            "formal":"Financial numerals","letter":"Letters"}
    codes = {f"item_{key}_{op}":title+" · "+lab for key,title in desc.items()
             for op,lab in [("raw","original"),("span","digit span"),("remain","complement")]}
    ids = np.concatenate([b["ids"] for b in obs["groups"]],axis=1)
    chosen = [i for i,(n,b,d) in enumerate(obs["cases"]) if b!=d]
    rows = [obs["cases"][j] for j in chosen]
    def collect(names):
        z = ids[[obs["names"].index(t) for t in names]][:,chosen].transpose(1,0,2)
        return [[numeral(seq) for seq in line] for line in z]
    answers = collect(codes)
    p = packed("Numbers outside equations",model,path,rows,collect(["base","target"]),
        [[n*b,n*d] for n,b,d in rows],list(codes.values()),answers,
        "The source is the word “Item”, a newline and one symbol. The same two heads receive the value of this symbol in the multiplication prompt. The last two versions keep the digit span or its complement and match the overall scale.",
        "notation")
    p.update(rows=chosen,symbols=obs["symbols"],defaultAll=True)
    assert len(chosen)==479
    totals = [sum(x[t]==n*d for x,(n,b,d) in zip(answers,rows)) for t in [6,7,8]]
    assert totals==({"q25":[325,394,27],"q35s":[283,389,28]}[k])
    return p


def factors(read,k,model):
    path = "generalization/data/factor_"+k
    obj = read(path)
    bits = "KQCSL"
    controls = ["a","h","d"]
    names = ["".join(t for j,t in enumerate(bits) if i&(1<<j)) or "None" for i in range(32)]
    arr = np.concatenate([v["ids"] for v in obj["batches"]],axis=1)
    def integer(z):
        vals = z.tolist()
        if 198 not in vals:return None
        vals = vals[:vals.index(198)]
        if len(vals) not in (3,4) or vals[0]==15 or not all(15<=x<=24 for x in vals):return None
        return int("".join(str(t-15) for t in vals))
    def collect(keys):
        idx = [obj["names"].index(t) for t in keys]
        return [[integer(seq) for seq in q] for q in arr[idx].transpose(1,0,2)]
    rows = obj["items"]
    a,h = rows[0][1:3]
    truth = [[n*a,n*h,n*d] for n,t,u,d in rows]
    assert all(t==a and u==h for _,t,u,_ in rows)
    matrix = collect(names)
    keep = collect(controls)
    selected = [0,1,2,8,3,11,31]
    baseline = [[line[i] for i in selected] for line in matrix]
    labels = ["First source","Key only","Query only","Skip only","Key + query","Key + query + skip","Second source"]
    j = next((i for i,(y,x,c) in enumerate(zip(truth,matrix,keep))
              if c==y and x[0]==y[0] and x[1]!=y[2] and x[2]!=y[2] and x[3]==y[2] and x[31]==y[2]),None)
    p = packed("Five routes at block 16",model+f" · {a} to {h}",path,rows,keep,truth,labels,baseline,
        "At every setting the multiplier value comes from the target equation. Choose which other inputs come from the second source. The query, surrounding entries and skip are changed at the equals sign and each later position. Eligibility checks all three equations.",
        "factors",first=j)
    p.update(defaultAll=True,allbits=matrix)
    assert sum(x[0]==y[-1] for x,y in zip(matrix,truth))==(135 if k=="test" else 510)
    return p


def prefix(seq,answer,tokens,end):
    goal = [tokens[int(t)] for t in str(answer)]+[end]
    for i,(x,y) in enumerate(zip(seq,goal,strict=True)):
        if x!=y:
            block = str(answer)[:i]
            if x==end:return block+" ⏎" if block else "⏎"
            return block+(str(tokens.index(x)) if x in tokens else "·")+"…"
    return answer


def turn(read,key,model):
    path = "generalization/data/chat_"+key+"_test"
    obs = read(path)
    first = {"q35s":15,"q35m":19,"g4":34,"q4":27}[key]
    tests = {"v"+str(first):f"All queries at block {first}", "pair":"Plain-format pair",
             "pos_E":"Equals sign", "pos_T":"Intervening template tokens", "pos_P":"Last prompt token",
             "pos_ETP":"Through the last prompt token","pos_D":"Only on generated digits",
             "pos_PD":"Last prompt token and generated digits","all":"Value at every block"}
    if key=="q4":
        tests["four"]="Four heads in block 27"
        tests["both"]="All heads at 27 and 31"
        tests["R0"]="Input embedding alone"
        tests["ngram"]="N-gram lookup alone"
        tests["both_inputs"]="Both inputs"
        assert obs["ids"]["both_inputs"]==obs["ids"]["target"]
    newline = {"q35s":19,"q35m":19,"g4":20,"q4":32}[key]
    line = obs["turns"][0]["start"]
    assert line[newline]==(107 if key=="g4" else 198)
    assert line[newline-1]==(4368 if key=="g4" else 74455)
    tests["pos_skip"+str(newline-1)]="Skip the assistant role"
    tests["pos_skip"+str(newline)]="Skip the newline after the role"
    tests["pos_at"+str(newline)]="Only the newline after the role"
    tokens = obs["meta"]["digits"]
    end = obs["meta"]["turn_stop"]
    rows = obs["pairs"]
    def collect(arms):
        return [[prefix(obs["ids"][k][j],n*(b if k=="clean" else d),tokens,end) for k in arms] for j,(n,b,d) in enumerate(rows)]
    p = packed("Queries in chat",model,path,rows,collect(["clean","target"]),[[n*b,n*d] for n,b,d in rows],
               list(tests.values()),collect(tests),
               "The user requests just the integer. Thinking is off. Hits require three digits and the end of the turn. On a miss only the prefix up to the first error is meaningful. A dot denotes another token and ⏎ an early turn end.",
               "turn")
    if key=="q35s":
        assert p["correct"][0]==150 and p["correct"][4]==39 and p["correct"][7]==142
    return p


def newlines(book,read,key,model):
    """Compare both omission tests on exactly the same requests."""
    paths = ["generalization/data/newline_"+key+"_"+v for v in ("original","before","after")]
    if book.partial and not all((P/(p+".json.gz")).is_file() for p in paths):
        return
    obs = [read(p) for p in paths]
    prompts = ["Original","Before","After"]
    rows = obs[0]["pairs"]
    goals = [[n*b,n*d] for n,b,d in rows]
    clean = [pair.copy() for pair in goals]
    labels = []
    lines = [[] for _ in rows]
    results = {}
    for prompt,path,q in zip(prompts,paths,obs,strict=True):
        assert q["pairs"]==rows
        end = 106 if key=="g4" else 248046
        numbers = q["meta"]["digits"]
        ids = {a:[v for batch in q["parts"] for v in batch["ids"][i]]
               for i,a in enumerate(q["spec"]["names"])}
        def parse(a,j):
            return prefix(ids[a][j],goals[j][int(a!="clean")],numbers,end)
        checks = [[parse("clean",j),parse("target",j)] for j in range(len(rows))]
        for j,ends in enumerate(checks):
            for slot,x in enumerate(ends):
                if clean[j][slot]==goals[j][slot] and x!=goals[j][slot]:
                    clean[j][slot]=f"({prompt}) {x}"
        places = q["spec"]["sites"]
        tests = {"all":"Full read", "skip_U":"Skip user newline "+str(places["U"]),
                 "skip_N":"Skip assistant newline "+str(places["N"]),
                 "just_U":"Only user newline", "just_N":"Only assistant newline"}
        labels.extend(prompt+" · "+name for name in tests.values())
        for j,line in enumerate(lines):
            line.extend(parse(a,j) for a in tests)
        if key=="q4":
            agents = {"two":"Both reads","two_skip":"Skip assistant newline in 27",
                "two_only":"Only assistant newline in 27","two_135":"Restore 135 everywhere after R",
                "at_E":"Restore 135 at equals","at_U":"Restore 135 at user newline",
                "two_N":"Restore 135 at assistant newline","two_rest":"Restore 135 elsewhere after R",
                "at_P":"Restore 135 at final prompt token","at_63":"Restore 63 at assistant newline",
                "at_86":"Restore 86 at assistant newline","mlp_N":"Restore M32 at assistant newline",
                "give":"Give 135 to the original at that token","give_mlp":"Give M32 to the original there",
                "lose":"Use 135 from Skip in Both","save":"Use 135 from Both in Skip",
                "lose_mlp":"Use M32 from Skip in Both","save_mlp":"Use M32 from Both in Skip"}
            tag = {"Original":"Standard assistant turn.","Before":"Prepend “Answer only.” to the request.",
                   "After":"Append “Answer only.” after the equation."}[prompt]
            results[prompt] = packed("Expert 135 in chat",model+" · "+prompt,path,rows,checks,goals,
                list(agents.values()),[[parse(a,j) for a in agents] for j in range(len(rows))],
                tag+" Both reads use four heads in block 27 and all heads in block 31. R is the multiplier. Skip omits the assistant newline at block 27. At that newline, change one expert’s input or the whole MLP response in block 32.",
                "turn")
    hits = [j for j,y in enumerate(goals) if clean[j]==y and lines[j][11]==y[1] and lines[j][12]!=y[1]]
    page = packed("Which newline?",model,paths[0],rows,clean,goals,labels,lines,
        "Before puts “Answer only.” first. After adds it after the equation. Then the user newline sits where the assistant newline used to be, six tokens after the multiplier. Eligibility requires both ordinary answers correct in all three layouts. Positions start at zero.",
        "turn",hits[0] if hits else None)
    page["paths"] = paths
    if key=="q35s":
        assert len(rows)-len(page["exceptions"])==96
        assert page["correct"]==[90,90,85,0,0,75,77,59,0,0,83,84,73,0,0]
    book.pages.append(page)
    book.pages.extend(results.values())


def extend(book,read,models):
    for key,model in models.items():
        book.pages.append(depth(read,key,model))
    for key in ["q25","q35s","q35m","q35b","g4","q4"]:
        if book.partial and not (P/("recent/data/"+key+"_paired.json.gz")).exists():continue
        book.pages.append(matched(read,key,models[key]))
    for key in ["q25","q35s","q35m","q35b","g4","q4"]:
        shared_first(book,read,key,models[key])
    for key in ("q25","q4"):
        for study in (("query","columns") if key=="q25" else ("columns","reset")):
            for tag in ("original","fresh"):
                src = f"expert/data/{study}_{key}_{tag}"
                if book.partial and not (P/(src+".json.gz")).exists():
                    continue
                book.pages.append(columns(read,key,models[key],study,tag,src))
    for tag,label,total in [("original","Original",(2220,69,1651,95)),("new","Fresh",(2198,76,1601,81))]:
        book.pages.append(follow(read,tag,models["q25"]+" · "+label,total))
    for key in ["q35m","q35b"]:
        if book.partial and not (P/("generalization/data/bridge_"+key+".json.gz")).is_file():continue
        book.pages.extend(bridge(read,key,models))
        if book.partial and not (P/("generalization/data/cross_words_"+key+".json.gz")).is_file():continue
        book.pages.append(cross_words(read,key,models))
    for key in ["q25","q35s"]:
        book.pages.append(notation(read,key,models[key]))
    for key in ["test","control"]:
        book.pages.append(factors(read,key,models["q25"]))
    path = "recent/data/q4_individual"
    obj = read(path)
    arms = {"read":"Both multiplier reads", "hold_135":"Restore expert 135", "hold_e":"Restore 135 only at =",
            "hold_later":"Restore 135 only later","hold_63":"Restore 63","hold_86":"Restore 86",
            "hold_all":"Restore the whole MLP","only_135":"Only 135 within the changed skip",
            "only_e":"Only 135 at = within that skip","insert_135":"Give 135 to the original run",
            "insert_all":"Give the whole MLP to the original run"}
    ids = {k:[seq for part in obj["parts"] for seq in part["ids"][k]] for k in
           ["clean","target",*["both_"+k for k in arms]]}
    panel = dict(meta=obj["meta"],cases=obj["cases"],ids=ids)
    n,hit = book.page("One expert at block 32","q4",panel,[("both_"+k,lab) for k,lab in arms.items()],
             "Change the multiplier value in four heads at block 27 and all heads at block 31. Restore inputs to individual experts at block 32. Every new product in this panel has a different first digit.",[path])
    assert n==200 and hit[:4]==[180,0,0,180] and hit[-2]==51
    for key in ["q35s","q35m","g4","q4"]:
        if book.partial and not (P/("generalization/data/chat_"+key+"_test.json.gz")).is_file():continue
        book.pages.append(turn(read,key,models[key]))
    for key in ["q35s","q35m","g4","q4"]:
        newlines(book,read,key,models[key])


P=Path(__file__).resolve().parents[1]


def columns(read,key,model,study,tag,src):
    obj = read(src)
    assert obj["meta"]["digits"]==list(range(15,25)) and obj["meta"]["nl"]==[198]
    raw = np.concatenate([v["ids"] for v in obj["parts"]],1)
    seq = {k:list(map(numeral,v)) for k,v in zip(obj["names"],raw,strict=True)}
    endpoints = list(zip(*(seq[k] for k in ("n","target","m","r","edited")),strict=True))
    if study=="reset":
        title = model+" · Reset · "+tag.capitalize()
        note = ("H predicts the tens and T the units. Keep and Reset make the same change when choosing the tens. "
                "Reset then runs the earlier tokens again without the donor change. Every generated token stays fixed. "
                "Copy forces just the donor’s tens prediction.")
        names = {"ME_keep":"M32 at = · Keep","ME_reset":"M32 at = · Reset",
                 "XE_keep":"Expert 135 at = · Keep","XE_reset":"Expert 135 at = · Reset",
                 "MH_keep":"M32 at H · Keep","MH_reset":"M32 at H · Reset",
                 "XH_keep":"Expert 135 at H · Keep","XH_reset":"Expert 135 at H · Reset",
                 "ME_full":"M32 at = from first digit","XE_full":"Expert 135 at = from first digit",
                 "copy":"Copy at H"}
        for mode,desc in (("ME_reset","M32 reset"),("copy","Copy")):
            for tail,text in [("T","read only at T"),("omit","skip T"),("27","27 only at T"),("31","31 only at T")]:
                names[mode+"_"+tail] = desc+" · "+text
                # The unchanged multiplier uses the same forward pass for all four windows.
                for u in ("m","r"):
                    seq[mode+"_"+tail+"_"+u+"b"] = seq[mode+"_"+u+"b"]
    elif study=="query":
        title = model+" · Writes · "+tag.capitalize()
        note = ("All four runs start from one question. Take the tens from either donor and the units from either multiplier. H is the position predicting the tens. T predicts the units. Copy forces the donor’s second prediction at the final layer.")
        names = {"E":"M20 at =","M20":"M20 at H","M20-T":"M20 at H · read only at T",
                 "M20-H7":"M20 at H · H7 only at T","M20-H8":"M20 at H · H8 only at T",
                 "M20-omit":"M20 at H · skip T","post20":"Entire state after block 20 at H",
                 "A22":"Heads 0, 4 and 6 at H","channel":"M22 channel 3533 at H",
                 **{"M"+str(i):"M"+str(i)+" at H" for i in range(16,24) if i!=20},
                 "early":"M16 to M20 at H","late":"M21 to M23 at H","every":"M16 to M23 at H",
                 "copy":"Copy at H","copy-T":"Copy · read only at T","copy-H7":"Copy · H7 only at T",
                 "copy-H8":"Copy · H8 only at T","copy-omit":"Copy · skip T"}
    else:
        title = model+" · Paths · "+tag.capitalize()
        note = ("Give the donor’s "+("M20 write" if key=="q25" else "input to expert 135 in block 32")+
                " at the equals sign. Let this change propagate freely or restrict which blocks can transmit it to the position predicting the tens. Change the multiplier separately.")
        names = {"full":"All effects of the change at =","all":"Through the hundreds position only",
                 "core":"Only heads 0, 4 and 6 of block 22" if key=="q25" else "Only blocks 34, 36, 37 and 38",
                 "other":"Complement of that selection","one":"All of block 22 only" if key=="q25" else "Block 37 only"}
        if key=="q4":
            names["whole"]="Full M32 write at ="
    assert {t+"_"+k for t in names for k in ["mb","md","rb","rd"]}==set(seq)-set(obj["names"][:7])
    rows = obj.get("inputs",obj.get("rows"))
    answers,labels,excluded = [],[],{}
    for i,(n,b,d,m,r,e) in enumerate(rows):
        expected = [n*b,n*d,m*e,r*e,n*d]
        if list(endpoints[i])!=expected:
            excluded[str(i)] = list(endpoints[i])
        goals = [10*(u*e//10)+n*v%10 for u in (m,r) for v in (b,d)]
        assert len(set(goals))==4 and not set(goals)&{w*k for w in (n,m,r) for k in range(1,10)}
        answers.append([[n,b,d,m,r,e],*[[seq[t+"_"+k][i] for k in ("mb","md","rb","rd")] for t in names]])
        labels.append(goals)
    success = [sum(seq[j+1]==goals and str(i) not in excluded for i,(seq,goals) in
                   enumerate(zip(answers,labels,strict=True))) for j in range(len(names))]
    assert rows[0]==[13,8,9,39,49,4] and labels[0]==[154,157,194,197]
    return dict(subject="Setting two answer digits",model=title,paths=[src],labels=list(names.values()),
            ids=answers,goals=[4]*len(names),correct=success,note=note,first=0,defaultAll=True,
            exceptions=excluded,mode="digits",q4=key=="q4")


def follow(read,tag,model,total):
    path = "decoder/data/follow_"+tag
    obs = read(path)
    tests = {"read":"Two heads", "linear":"Local derivatives only", "response":"128 nonlinear responses per MLP",
             "removed":"All except those 128", "gate":"Add gate curvature", "cross":"Add product term",
             "quadratic":"All second-order terms", "rebuilt":"Full reconstruction",
             "random0":"128 random channels", "hold20":"Hold M20", "lose20":"Linearize M20",
             "hold22":"Hold M22","lose22":"Linearize M22"}
    ids = dict(zip(obs["conditions"],np.concatenate([a["ids"] for a in obs["data"]],axis=1)))
    def collect(arms):
        def parse(seq):
            return int((seq[:3]-15)@[100,10,1]) if all(15<=q<25 for q in seq[:3]) and seq[0]!=15 and seq[3]==198 else None
        return [[parse(ids[k][j]) for k in arms] for j in range(len(obs["cases"]))]
    y = [[n*b,n*d] for n,b,d in obs["cases"]]
    x = collect(tests)
    assert tuple(sum(a[i]==goal[1] for a,goal in zip(x,y)) for i in range(4))==total
    return packed("Nonlinear responses",model,path,obs["cases"],collect(["clean","target"]),y,
              list(tests.values()),x,
              "Change just the multiplier read in H7 and H8. Compare the usual calculation to linearizing the MLPs in blocks 16 through 23 around each original equation. The reference follows this edit’s actual tokens. Hold fixes one MLP at that reference.","follow")


def bridge(read,key,models):
    path = "generalization/data/bridge_"+key
    obs = read(path)
    other = "q35m" if key=="q35b" else "q35b"
    tokens = obs["meta"]["digits"]
    end = obs["meta"]["nl"][0]
    rows = obs["rows"]
    labels = {"raw":"Donor values unchanged","native":"Local digit means","center":"Match means and scale",
              "wrong":"Cycle the digit labels","perm1":"Permute coordinates","switch":"Swap groups 2 and 3",
              "span":"Project onto local digit span","rest":"Orthogonal complement",
              "words":"Align on alphabetic tokens","scramble":"Shuffle token pairs","digits":"Align on the nine digits"}
    for suffix,role in [("full","Block 19"),("pair","H15 and H11"),("both","Blocks 19 and 23")]:
        tests = {k+"_"+suffix:lab for k,lab in labels.items()}
        def collect(arms):
            table = {k:[seq for part in obs["results"] for seq in part[k]["ids"]] for k in arms}
            return [[prefix(table[k][i],n*(b if k=="clean" else d),tokens,end) for k in arms] for i,(n,b,d) in enumerate(rows)]
        title = models[other].replace("Qwen3.5-","")+" → "+models[key].replace("Qwen3.5-","")+" · "+role
        page = packed("Between Qwen3.5 checkpoints",title,path,rows,collect(["clean","target"]),
                [[n*b,n*d] for n,b,d in rows],list(tests.values()),collect(tests),
                "Move a multiplier value between models at the same block. Each digit mean uses 29 other left inputs. Alphabetic alignment uses 1,024 tokens with no arithmetic prompt. Digit alignment is fitted to all nine answers to the matching problem. A dot is a non-digit and ⏎ is an early newline.","bridge")
        yield page


def cross_words(read,key,models):
    path = "generalization/data/cross_words_"+key
    obs = read(path)
    other = "q35m" if key=="q35b" else "q35b"
    title = models[other].replace("Qwen3.5-","")+" → "+models[key].replace("Qwen3.5-","")
    symbols = dict(zip(obs["meta"]["digits"],"0123456789",strict=True))
    end, = obs["meta"]["nl"]
    rows = obs["rows"]

    def parse(seq):
        if end not in seq:
            return None
        word = "".join(symbols.get(i,"?") for i in seq[:seq.index(end)])
        return int(word) if word.isdigit() and not word.startswith("0") and len(word) in (2,3) else None

    words = "one two three four five six seven eight nine".split()
    result = {k:list(map(parse,ys)) for k,ys in zip(obs["controls"]+obs["arms"],obs["ids"],strict=True)}
    assert result["base"]==result["sham"]
    names = [
        ("direct_word","English word"),
        ("scaled_word","English, adjusted"),
        ("offset","Cycled · score original goal"),
        ("offset","Cycled · score supplied word"),
        ("selfword","Recipient’s own word"),
        ("direct_ascii","ASCII digit"),
        ("direct_full","Full-width digit"),
        ("direct_han","Chinese numeral"),
        ("direct_formal","Chinese financial numeral"),
        ("direct_letter","Letter A–I"),
        ("raw","Donor’s arithmetic means"),
        ("local","Local arithmetic means"),
    ]
    endpoints = list(zip(result["base"],result["target"],strict=True))
    goals = [[n*b,n*d] for n,b,d in rows]
    xs = [[result[arm][i] for arm,_ in names] for i in range(len(rows))]
    out = packed("Words from another model",title,path,rows,endpoints,goals,[v for _,v in names],xs,
                 "The source sees Item, a newline and a single symbol. The recipient uses the final token’s values at blocks 19 and 23 and generates freely. The two cycled rows score the very same output against different products.",
                 "words",first=0)
    out["goals"][3]=2
    out["correct"][3]=sum(k[3]==n*(1+d%9) and str(i) not in out["exceptions"]
                            for i,((n,b,d),k) in enumerate(zip(rows,xs,strict=True)))
    out["symbols"]=words
    if key=="q35m":
        assert out["correct"][:5]==[200,197,0,190,199]
    return out


def matched(read,key,model):
    """Show both exact outputs for each rule and flag clean failures separately."""
    path = "recent/data/"+key+"_paired"
    obs = read(path)
    digit = {v:j for j,v in enumerate(obs["meta"]["digits"])}
    end = obs["meta"]["nl"][0]

    def parse(seq):
        for j,v in enumerate(seq):
            if j and v==end:
                return int("".join(str(digit[x]) for x in seq[:j]))
            if v not in digit or (digit[v]==0 and not j and seq[1]!=end):
                return None
        return None

    isolated = {tuple(c):parse(y) for c,y in zip(obs["facts"],obs["isolated"],strict=True)}
    idx = obs["site"]
    rules = [("before",0,"Before"),("before",1,"Before"),("after",0,"After"),("after",1,"After"),
             ("delay",0,"Delay"),("restore",0,"Restore"),("rescue",0,"Rescue"),
             ("edge",0,"Value alone"),("donor",0,"Donor value alone")]
    labels = [s+" · "+("M" if goal==0 else "P") for _,goal,s in rules]
    arms = obs["arms"]
    assert arms["clean"][::2]==arms["clean"][1::2] and arms["identity"]==arms["clean"]
    ids,exceptions = [],{}
    totals = [0]*len(labels)
    cases = []
    for i,row in enumerate(obs["cases"]):
        n,b = row["base"]
        (a,c),(e,f) = row["donors"]
        assert a*c==e*f and c!=f
        p = row["partial"]
        assert p==10*a*c+(n%10)*b and len({p,n*b,n*c,n*f})==4
        base = parse(arms["clean"][2*i])
        clean = [base,isolated[(n//10,b)],isolated[(a,c)],isolated[(e,f)]]
        if clean!=[n*b,(n//10)*b,a*c,e*f]:
            exceptions[str(i)] = clean
        values = [[n,b,a,c,e,f]]
        success = []
        for j,(label,goal,_) in enumerate(rules):
            output = [parse(x) for x in arms[label][2*i:2*i+2]]
            values.append(", ".join(str(x) if x is not None else "—" for x in output))
            ok = output==([p,p] if goal else [n*c,n*f]) and str(i) not in exceptions
            success.append(ok)
            totals[j] += int(ok)
        ids.append(values)
        if success[3]:cases.append(i)
    assert len(ids)==160
    first = cases[0] if cases else 0
    if key in ("q25","q35b"):
        first = next(i for i in cases if ids[i][0][:2]==[88,4])
    note = (f"Before and After add the donor minus local fact difference at the multiplier and equals sign on either side of block {idx}. M changes the multiplier. P replaces the tens partial product. Both donors must give the predicted answers in order.")
    return dict(subject="Two donors, one product",model=model,paths=[path],labels=labels,ids=ids,
                correct=totals,goals=[j for _,j,_ in rules],note=note,exceptions=exceptions,
                first=first,mode="matched",examples=cases)


def depth(read,key,model):
    """Match causal prefixes. Do not interpret predictions following a mismatch."""
    group = "whole" if key in ("sm2","sm3","olmo","g41","g42") else "recent"
    if key in ("qa","qb"):group="geometry"
    path = group+"/data/"+key+"_dev"
    obs = read(path)
    meta = obs["meta"]
    kinds = meta["layers"]
    end = meta["nl"][0]
    rows = obs["pairs"]
    if "answers" in meta and len(meta["answers"][0])==1:
        lookup = {ids[0]:str(i+100) for i,ids in enumerate(meta["answers"])}
        def parse(seq,answer):
            if lookup.get(seq[0])!=str(answer):
                return "⏎" if seq[0]==end else lookup.get(seq[0],"·")+"…"
            return answer if seq[1]==end else str(answer)+"·…"
    else:
        tokens = meta.get("digits")
        if tokens is None:
            tokens = [meta["answers"][i][-1] for i in range(10)]
            assert all([tokens[int(x)] for x in str(i+100)]==v for i,v in enumerate(meta["answers"]))
        def parse(seq,answer):
            return prefix(seq,answer,tokens,end)
    def collect(arms):
        return [[parse(obs["ids"][k][j],n*(b if k=="clean" else d)) for k in arms]
                for j,(n,b,d) in enumerate(rows)]
    tests = []
    labels = ["Replace R before","Replace R after","R for this block","Value at R"]
    for i in range(len(kinds)):
        tests.extend([f"R{i}",f"R{i+1}" if i+1<len(kinds)else "reference",f"temp{i}",f"v{i}"])
    truth = [[n*b,n*d] for n,b,d in rows]
    answers = collect(tests)
    assert len(rows)==54 and obs["ids"]["identity"]==obs["ids"]["reference"]
    p = packed("Every block",model,path,rows,collect(["clean","target"]),truth,labels*len(kinds),answers,
              "Follow the same multiplier change through the 54 development contrasts. R is the right operand. Either replace its residual, replace it temporarily, or change its value alone. The target prefixes are supplied for scoring.",
              "depth")
    before,after,temp,value = np.array(p["correct"]).reshape(-1,4).T
    i = int(np.argmax(before-after))
    assert np.all(after[:-1]==before[1:]) and after[-1]==0
    assert value[i]==max(value) and sum(value==max(value))==1
    p["layer"] = i
    if group=="geometry":
        p["note"]+=f" The forecast from output weights was block {obs['forecast']}. The measured drop is at block {i}."
    p["kinds"] = kinds
    p["first"] = next(j for j,line in enumerate(answers)
                      if str(j) not in p["exceptions"] and line[4*i]==line[4*i+3]==truth[j][-1]
                      and line[4*i+1]!=truth[j][-1])
    return p


def shared_first(book,read,key,model):
    """Two views distinguish free answers from predictions on one supplied prefix."""
    q,path=book.get(key,"cache_free")
    if q is None:
        return
    block=q["read"]
    candidates=[]
    for row,base,target,late,split in zip(q["pairs"],*[q["ids"][k] for k in
        ("clean","target","E_late","split")],strict=True):
        n,b,d=row
        digits=q["meta"]["digits"]
        def answer(v):
            return [digits[int(x)] for x in str(v)]+q["meta"]["nl"]
        assert n*b//100==n*d//100 and n*b%10!=n*d%10
        if base==answer(n*b) and target==split==answer(n*d) and late==target[:2]+base[2:]:
            candidates.append(row)
    assert candidates
    n,h=book.page("Same first digit",key,q,[
        ("R_early",f"Early · R through {block}"),("E_late",f"Late · = after {block}"),
        ("split","Early and late"),("R_all","R at every block"),("E_all","= at every block"),
        ("RE_all","Both at every block"),("RE_late","Both in late blocks"),
        ("R_one","Best R with = throughout"),("both","Best block for each position")],
        "Both endpoints start with the same digit and change both remaining digits. Each change supplies a prompt state to the answer queries. The first prediction is fixed to the original. The later digits are generated freely. R is the right operand.",
        [path],start=candidates[0])
    assert (n,h[:3])=={"q25":(266,[73,24,266]),"q35s":(300,[0,76,300]),
        "q35m":(300,[0,102,295]),"q35b":(300,[0,87,300]),
        "g4":(276,[0,61,269]),"q4":(300,[0,292,300])}[key]
    book.pages[-1]["mode"]="common"
    obj,source=book.get(key,"units")
    if obj is None:
        return
    assert obj["rows"]==q["pairs"] and obj["meta"]==q["meta"] and obj["site"]==block
    a,b=obj["heads"]
    arms={"late":"Late only","relay":"Via the hundreds token","direct":"Other paths","split":"Both paths",
          "only":f"Other paths · only R at {block}","omit":f"Other paths · omit R at {block}"}
    for k,what in [("add","Supply"),("back","Restore")]:
        for suffix,label in [("first",f"H{a}"),("second",f"H{b}"),("pair","both heads"),
                             ("rest","other heads"),("all","all heads")]:
            arms[k+"_"+suffix]=what+" · "+label
    digits=obj["meta"]["digits"]
    end=obj["meta"]["nl"][0]
    rows=[]
    bins=[]
    exceptions={}
    value=np.concatenate([p['ids'] for p in obj['parts']],axis=1)
    assert value.shape==(len(obj["arms"]),len(q["pairs"]),4)
    for i,(n,b,d) in enumerate(q["pairs"]):
        y=dict(zip(obj["arms"],value[:,i].tolist(),strict=True))
        base=prefix(y["clean"],n*b,digits,end)
        target=prefix(y["target"],n*d,digits,end)
        if base!=n*b or target!=n*d:
            exceptions[str(i)]=[base,target]
        matched=(str(i) not in exceptions and prefix(y["split"],n*d,digits,end)==n*d
                 and y["late"][:2]==y["target"][:2])
        if matched:
            assert all(y[k][:2]==y["target"][:2] for k in arms)
        bins.append("other" if not matched else "old" if y["late"][2]==digits[n*b%10] else "match")
        rows.append([[n,b,d],*[digits.index(y[k][2]) if y[k][2] in digits else None for k in arms]])
    wins=[sum(r[i]==r[0][0]*r[0][2]%10 and g!="other" for r,g in zip(rows,bins)) for i in range(1,len(arms)+1)]
    assert wins[3]==len(rows)-bins.count("other")
    page=dict(subject="Paths to the units digit",model=model,paths=[source],ids=rows,
        group=bins,exceptions=exceptions,labels=list(arms.values()),goals=[2]*len(arms),
        correct=wins,first=bins.index("old") if "old" in bins else bins.index("match"),mode="units",
        note=f"Supply = after block {block}. Add the multiplier through block {block} via the states carried between blocks at the hundreds token, via all other paths, or both. Supply and Restore change value reads only when predicting the units digit in block {block}.")
    print(page["subject"],model,bins.count("old"),wins)
    book.pages.append(page)
