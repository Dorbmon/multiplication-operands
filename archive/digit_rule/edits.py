"""Paired interventions on the channels of the extracted leading-digit rule."""
import gzip,json
import numpy as np
from factors import Rule,ROOT,SEEDS,SITES,DATA,TRAIN,name
from plan import new_pairs
from panel import sample

K=(8,32,128,512)
SIZE=128
PROPOSALS=('estimate','left_wrong','right_only','additive','adjusted','centered','opposite')
def interventions(panel):
    # Action, mask name, estimator if supplied.
    arms=dict(clean=(),target=(),read=(),later=(),sham=(),
               hold_all=('hold','all'),insert_all=('insert','all'))
    for k in K:
        for a in ['hold','only','copy','insert']:
            arms[a+str(k)]=(a,str(k))
    for group in ['last','prev','early','variance','weighted',*['random'+str(i)for i in range(len(SEEDS))]]:
        arms['hold_'+group]=('hold',group)
    for k in (32,128):
        for a in ['predict','restore']:
            for method in PROPOSALS:
                if k==32 and method not in ['estimate','additive']:continue
                arms[a+'_'+method+str(k)]=(a,str(k),method)
    return arms

def cases(panel):
    if panel=='first':return [[n,r,s]for n,b,d in new_pairs()for r,s in ((b,d),(d,b))]
    assert panel=='free'
    return [list(r) for r in sample('test')]

def standard(key):
    rule=Rule(name(key,'original','small'))
    order=rule.selection()
    blocks=rule.blocks
    masks={i:{}for i in blocks}
    generators=[np.random.default_rng(q+4713)for q in SEEDS]
    for i in blocks:
        a=masks[i]
        for k in K:a[str(k)]=[int(h%rule.width) for h in order[:k]if rule.block(h)[0]==i]
        keep=a[str(SIZE)]
        end=blocks[-1]
        a.update(last=keep if i==end else[],prev=keep if i==end-1 else[],
                 early=keep if i<=end-2 else[])
        for j,rng in enumerate(generators):
            a['random'+str(j)]=rng.choice(rule.width,size=len(keep),replace=False).tolist()
    return masks

def write(label,data):
    p=DATA/(label+'.json.gz')
    tmp=p.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(data,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    tmp.replace(p)
def read_record(label):
    with gzip.open(DATA/(label+'.json.gz'))as x:return json.load(x)
