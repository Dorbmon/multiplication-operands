"""Independent standard-library recount of three Qwen4 experiments."""
from base64 import b64decode
from math import comb
import gzip,json
from pathlib import Path
from struct import unpack

ROOT=Path(__file__).resolve().parents[1]
TAGS=("original","fresh")
FILES=["generalization/data/q4_two_reads.json.gz"]+[
    f"expert/data/{s}_q4_{t}.json.gz" for t in TAGS for s in ("history","reset","signals")]
TABLES=["two_reads_switches","history_grid","history_effects","history_original","history_fresh",
        "signals_focus","signals_fixed"]

def trim(name,raw):
    assert name in FILES
    data=json.loads(gzip.decompress(raw))
    for part in data["parts"]:del part["scores"]
    return gzip.compress(json.dumps(data,separators=(",",":")).encode(),mtime=0)

def load(name):
    assert name in FILES
    data=json.load(gzip.open(ROOT/name))
    assert data["meta"]["digits"]==list(range(15,25)) and data["meta"]["nl"]==[198]
    return data

def table(name):
    assert name in TABLES
    return [[k.strip() for k in line.rstrip(" \\").split("&")]
            for line in (ROOT/"tables"/(name+".tex")).read_text().splitlines()]

def tokens(n):
    return [15+int(x) for x in str(n)]+[198]

def read_test():
    trial=load(FILES[0])
    assert len(trial["rows"])==74
    scores={}
    for j,k in enumerate(trial["plan"]):
        outputs=[t for part in trial["parts"] for t in part["ids"][j]]
        values=[0]*4
        for y,(n,d) in zip(outputs,trial["rows"],strict=True):
            assert n*3<1000 and d in range(4,10)
            for col,b in enumerate((d,1,2,3)):
                a=tokens(n*b)
                values[col]+=y[:len(a)]==a
        scores[k]=values
    for i in range(4):assert scores["base"+str(i)][(i+1)%4]==74
    for row in table("two_reads_switches"):
        i=int(row[0])
        assert list(map(int,row[1:6]))==[(i>>j)&1 for j in range(5)]
        for x,j in enumerate((6,11)):
            assert list(map(int,row[j:j+4]))==scores[f"p{x}_{i}"]
        assert scores[f"p0_{i}"][1]==(0 if i&1 else 74)
    print("Target products with starting multipliers 1, 2, 3",*[scores[f"ref{i}_both"][0] for i in range(3)])

def targets(tag):
    obs=load(f"expert/data/reset_q4_{tag}.json.gz")
    results={}
    for index,key in enumerate(obs["names"]):
        results[key]=[a for part in obs["parts"] for a in part["ids"][index]]
    gold,copy,mask=[],[],[]
    for i,(n,b,d,m,r,e) in enumerate(obs["rows"]):
        clean=all(results[key][i]==tokens(z) for key,z in
                  zip(("n","target","m","r","edited"),(n*b,n*d,m*e,r*e,n*d),strict=True))
        for j,name in enumerate(("mb","md","rb","rd")):
            x=n*(b,d)[j%2]
            y=(m,r)[j//2]*e
            pred=results["ME_keep_"+name][i]
            assert pred[:2]==results["ME_reset_"+name][i][:2] and x%10!=y%10
            mask.append(clean and pred[:2]==tokens(y)[:2])
            gold.append(15+x%10)
            copy.append(15+y%10)
    assert len(gold)==588
    return obs["rows"],gold,copy,mask

def unpack_sets(trial,size):
    data=[[] for _ in range(size)]
    for part in trial["parts"]:
        width=part["n"]*4
        ids=unpack("<"+"i"*(width*size),b64decode(part["ids"],validate=True))
        for i,x in enumerate(data):x.extend(ids[i*width:(i+1)*width])
    assert all(len(x)==588 for x in data)
    return data

def score(guess,y,copy,mask):
    keep=[v==y[i] and mask[i] for i,v in enumerate(guess)]
    donor=sum(v==copy[i] and mask[i] for i,v in enumerate(guess))
    return [sum(keep),donor,sum(all(keep[i:i+4]) for i in range(0,588,4))]

def scan(tag,frozen):
    rows,y,copy,mask=targets(tag)
    trial=load(f"expert/data/history_q4_{tag}.json.gz")
    assert trial["rows"]==rows
    bits=[t+str(i) for i in range(33,40) for t in "EH" if i>33 or t=="E"]
    assert bits==trial["bits"]
    data=unpack_sets(trial,8192)
    head=tag[0].upper()
    allcases=[True]*588
    raw=[score(v,y,copy,allcases) for v in data]
    matched=[score(v,y,copy,mask) for v in data]
    e=sum(1<<i for i,k in enumerate(bits) if k.startswith("E"))
    h=8191-e
    idx=[0,e,h,8191]+[1<<j for j in range(13)]+[8191-(1<<j) for j in range(13)]
    for line,j in zip(table("history_"+tag),idx,strict=True):
        assert list(map(int,line[2:5]+line[9:12]))==raw[j]+matched[j]
    for line in table("history_grid"):
        if line[0]!=head:continue
        k=int(line[1])
        ids=[j for j in range(8192) if j.bit_count()==k]
        winner=max(ids,key=lambda j:matched[j][0])
        best=frozen.setdefault(k,winner)
        assert int(line[2])==len(ids) and [int(z) for z in line[5:]]==[matched[winner][0],winner,best,*matched[best]]
    for line in table("history_effects"):
        if line[0]!=head:continue
        b=1<<bits.index(line[1])
        # Average once within each subset size, then average the 13 means.
        for i,values in enumerate([raw,matched]):
            totals=[0]*13
            for j in range(8192):
                if not j&b:totals[j.bit_count()]+=values[j+b][0]-values[j][0]
            mean=sum(x/comb(12,k) for k,x in enumerate(totals))/13
            assert abs(float(line[2+3*i])-mean)<.05000001
    print(tag,sum(mask),"Keep, E, H, Reset",*[matched[j][0] for j in idx[:4]])
    return data

def signals(tag,previous,frozen):
    rows,y,copy,mask=targets(tag)
    trial=load(f"expert/data/signals_q4_{tag}.json.gz")
    assert trial["rows"]==rows
    grid=unpack_sets(trial,4*192)
    head=tag[0].upper()
    for i,key in enumerate(("37K","37R","38K","38R")):
        pos,other=(8,10) if i<2 else (10,8)
        data=grid[i*192:i*192+192]
        for j in (0,1):
            assert data[j*127]==previous[(j<<pos)|((i%2)<<other)]
        for kind,m in (("All",[True]*588),("Match",mask)):
            values=[score(v,y,copy,m) for v in data]
            row,=[line for line in table("signals_focus") if line[:3]==[head,kind,key]]
            short=[values[j] for j in (0,7,120,127)]
            assert list(map(int,row[3:16]))==[sum(m),*sum(short,[])]
            best=max(range(32),key=lambda h:values[128+h][0])
            kept=frozen.setdefault((key,kind),best)
            row,=[line for line in table("signals_fixed") if line[:3]==[head,kind,key]]
            assert list(map(int,row[4:]))==[best,values[128+best][0],kept,*values[128+kept],*values[160+kept]]
            if kind=="Match":
                print(tag,key,"baseline, lag, memory, both",*[v[0] for v in short],"fixed head",kept,values[128+kept][0])

def check():
    read_test()
    h,s={},{}
    for t in TAGS:signals(t,scan(t,h),s)

if __name__=="__main__":
    if not __debug__:raise SystemExit("Use Python with assertions enabled.")
    check()
    print("Qwen4 counts agree with the tables.")
