"""Fixed read sites, backgrounds and role assignments. No model import."""
import gzip,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
sys.path[:0]=[str(ROOT.parent/'expert'),str(ROOT.parent/'recent')]
from fixed_plan import grid,BACKGROUNDS
from plan import PROMPTS
SITES={'q25':(16,20,7,8),'q35s':(15,17,0,3)}
RANKS=(1,2,4,8,16,32)
ALL=[(n,b)for n in range(10,100)for b in range(1,10)]
def variants(key):
    i,j,h,f=SITES[key]
    return dict(pair=(None,[h,f]),first=(None,[h]),second=(None,[f]),rest=(None,'rest'),
                all=(None,None),**({'small':([10,11],[h,f])}if key=='q25'else {}))
def name(key,prefix,anchor):return f'{key}_{prefix}_{anchor}'
def arm(variant):
    a=['sum','mix','joint','center','scale','pre','only']
    if variant=='pair':
        a+=['background','left','right','skip','pure','within','minus','reverse','match',
                 'left_g','right_g','rotate','linear','linear_scale']
        a+=[v+str(k)for v in ('rank','omit')for k in RANKS]
    return a
def save(label,data):
    DATA.mkdir(exist_ok=True)
    p=DATA/(label+'.json.gz')
    tmp=p.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(data,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    tmp.replace(p)
def load(label):
    with gzip.open(DATA/(label+'.json.gz'))as h:return json.load(h)
