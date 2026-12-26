"""Role assignments and arithmetic checks shared across the measurement and replay."""
import sys,gzip,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
sys.path[:0]=[str(ROOT.parent/'recent'),str(ROOT.parent/'expert')]
from matched import panel,facts
from panel import extra_rectangles,DEV
from checkpoints import PREFIX
from plan import FRESH
PREFIXES={'original':PREFIX,'fresh':FRESH}
LAYERS={'q25':(20,),'q35s':(17,19),'q4':(32,)}
REFS=list(range(50,60))+list(range(80,90))
LHS=list(range(10,100))
RHS=list(range(3,10))
TEMPLATES=('one','zero','two','avg','ten','left','right','digits','tens','units','linear','number_l','number_r')
EXCHANGE=('same','whole','delete','actual','prior_control','prior_size',*TEMPLATES,
           'left_gate','right_gate','size','control','matched','negative')
FORWARD=('same','whole','sum','mixed','left','right','one','additive','zero','two','avg','ten',
         'digits','linear','actual_l','actual_r','wrong')
VERIFY=('same','delete','restore','one','zero','two','avg','digits','negative')
def table(stem):
    with gzip.open(DATA/(stem+'.json.gz'))as f:return json.load(f)
def label(key,layer,prefix):
    return f'{key}_{layer}_{prefix}'
def panels():
    rect=extra_rectangles()
    c=panel()
    cross=[[r[t]for t in choice]for r in c for choice in ((0,1,2),(1,0,3))]
    a=np.array(rect)
    b=np.array(cross)
    assert a.shape==(918,4)and b.shape==(862,3,4)
    rows=np.vstack([a,b.reshape(-1,4)])
    for n,r,m,d in rows:
        assert n//10 not in DEV and m//10 not in DEV and r in RHS and d in RHS
        assert len({x*y//100 for x,y in facts((n,r,m,d))})==4
    return a,b
def prompts():
    # All 900 possible two-digit by one-digit facts including zero.
    # Capturing all inputs guarantees a single indexing convention.
    return [(n,b)for n in LHS for b in range(10)]
def locations(rect):
    n,b,m,d=np.moveaxis(rect,-1,0)
    return np.stack([(n-10)*10+b,(m-10)*10+b,(n-10)*10+d,(m-10)*10+d],axis=-1)
