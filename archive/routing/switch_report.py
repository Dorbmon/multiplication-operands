"""Evaluate exact operation changes with the newline included."""
import numpy as np
import json
from plan import directed,grid,PREFIX
from switch_plan import trials,predictions

NAMES={
 'base':'Original','target':'New operator','A0':'A0 at $O$','M0':'M0 at $O$',
 'O7':'Only B7','O07':'Through B7','except7':'All except B7','O016':'Through B16',
 'get7_3':'B7.H3 at $R$','get7_all':'B7 at $R$','R0':'$R$ from B0',
 'R14':'$R$ from B14','R15':'$R$ from B15','R16':'$R$ from B16','R17':'$R$ from B17',
 'r14':'Set $R$ at B14','r15':'Set $R$ at B15','r16':'Set $R$ at B16',
 'E14':'Set $E$ at B14','E16':'Set $E$ at B16','E17':'Set $E$ at B17',
 'get14_13':'B14.H13','get14_7-13':'B14.H7,13','kv14_7-13':'Their $K,V$ at $R$','v14_7-13':'Only $V$ at $R$',
 'get14_all':'B14, all heads','get16_7':'B16.H7','get16_8':'B16.H8',
 'get16_7-8':'B16.H7,8','first16_7-8':'Only at $E$','later16_7-8':'Only after $E$',
 'q16_7-8':'Their queries','k16_7-8':'Their $K$ at $R$','v16_7-8':'Their $V$ at $R$',
 'qk16_7-8':'Queries and $K$','qkv16_7-8':'Queries and $K,V$','get16_all':'B16, all heads',
 'M0_R':'Hold $R$ fixed','M0_E':'Hold $E$ fixed',
 'stop7_3':'Restore B7.H3','stop7_all':'Restore B7','stop14_13':'Restore B14.H13',
 'stop14_7-13':'Restore B14.H7,13','stop14_all':'Restore B14',
 'stop16_7':'Restore B16.H7','stop16_8':'Restore B16.H8','stop16_7-8':'Restore B16.H7,8','stop16_all':'Restore B16'
}
def compare(y,z):
    return [int((y&~z).sum()),int((~y&z).sum()),int((y&z).sum())]
def evaluate(data,load,table):
    assert data['trace']['selected']==[7,7]and data['relay']['oneH']==[3,3]
    assert data['head']['heads']==[13,13]and load('head')['selection']==14
    o=load('switch')
    assert o['prefix']==PREFIX and o['meta']==load('head')['meta']
    assert o['cases']==grid('test') and o['directions']==list(map(list,directed()))
    spec=trials()
    assert o['plan']==json.loads(json.dumps(spec))
    ids=np.array(o['ids'])
    assert ids.shape==(539,4,len(spec),4)
    def fits(x,values):
        out=np.ones(x.shape[:2],dtype=bool)
        for j,v in enumerate(values):
            label=[15+int(z)for z in str(v)]+[198]
            out[j]=(x[j,:,:len(label)]==label).all(1)
        return out
    truth=np.array([predictions(*row)for row in o['cases']])
    assert np.all(truth[:,0]!=truth[:,1])and np.all(truth[:,0]!=truth[:,2])
    result={}
    eligible=[]
    transfers=[]
    for i,(a,b) in enumerate(directed()):
        x=ids[:,i]
        assert np.array_equal(x[:,:2],ids[:,i^1,:2][:,::-1])
        if a==0:assert np.array_equal(x[:,0],ids[:,0,0])
        orig,goal=truth[:,a],truth[:,b]
        base=fits(x,orig)
        target=fits(x,goal)
        assert not np.any(base&target)
        ok=base[:,0]&target[:,1]
        short=ok&(orig>=10)&(orig<=99)&(goal>=10)&(goal<=99)
        first=ok&(target[:,1])&(x[:,0,0]!=x[:,1,0])
        arm={}
        for j,k in enumerate(spec):
            y=target[:,j]
            arm[k]=dict(raw=int(y.sum()),hit=int((y&ok).sum()),base=int((base[:,j]&ok).sum()),
               short=int((y&short).sum()),short_base=int((base[:,j]&short).sum()),
               first=int(((x[:,j,0]==x[:,1,0])&first).sum()),first_exact=int((y&first).sum()))
        assert not arm['base']['hit'] and arm['target']['hit']==int(ok.sum())
        result[i]=dict(n=int(ok.sum()),short=int(short.sum()),first=int(first.sum()),arms=arm)
        eligible.append(ok)
        transfers.append(target)
    both=np.logical_and.reduce(eligible)
    counts=np.sum(np.stack(transfers),axis=0)
    result['matched']=dict(n=int(both.sum()),arms={k:int(((counts[:,j]==4)&both).sum())for j,k in enumerate(spec)})
    assert not set(NAMES)-set(spec)
    def line(k,name):
        return [name,*[result[i]['arms'][k][m] for m in ('hit','short','raw')for i in range(4)]]
    rows=[['Available',*[result[i][m]for m in ('n','short')for i in range(4)],*([539]*4)]]
    summary={'base','target','A0','M0','O7','O07','except7','O016','R0','R14','R15','r14','r15',
     'get14_13','get14_7-13','kv14_7-13','v14_7-13','get14_all','get16_7','get16_8','get16_7-8','qk16_7-8',
     'get16_all','M0_R','M0_E','stop7_all','stop14_13','stop14_7-13','stop14_all','stop16_7','stop16_8','stop16_7-8','stop16_all'}
    rows.extend(line(k,name) for k,name in NAMES.items() if k in summary)
    table('switch',rows)
    from uncertainty import paired
    v=np.concatenate(transfers)
    n=np.tile(np.array(o['cases'])[:,0],4)
    ok=np.concatenate(eligible)
    result['paired']={}
    for a,b in [('get14_7-13','get16_7-8'),('stop16_7-8','stop14_7-13'),('R14','R15'),('get14_7-13','get14_all')]:
        result['paired'][a+'-'+b]=paired(n,v[:,list(spec).index(a)],v[:,list(spec).index(b)],ok)
    return result
