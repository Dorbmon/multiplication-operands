"""Answer history effects on a fixed channel and the actual next digit."""
import gzip,json
import numpy as np
from depth_report import SLOPE,count
from receiver_plan import rows,target
from plan import DATA,ROOT

def analyze(study,native):
    ps=rows('native')
    n,b=np.array(ps).T
    p=n*b
    wanted=target(p)
    h=p//100
    assert study['prefix']==native['prefix']
    arms={k:{name:np.concatenate([g[k][name]for g in study['groups']])
             for name in ('ids','logits','z')}for k in study['groups'][0]}
    for k,z in arms.items():
        y,l,a=z['ids'],z['logits'],z['z']
        assert y.shape==(len(n),4)and l.shape==(len(n),10) and a.shape==n.shape
        assert np.isfinite(l).all()and np.isfinite(a).all()
        valid=(y[:,1]>=15)&(y[:,1]<=24)
        assert (l.argmax(-1)[valid]+15==y[valid,1]).all()
        q='base' if k in ('base','free_true') else 'correct'
        if k in ('lower','higher')or k.startswith('restore_'):q='lower'if 'lower'in k else 'higher'
        if k.startswith('digit'):assert (y[:,0]==15+int(k[5:])).all()
        else:assert (y[:,0]==arms[q]['ids'][:,0]).all()
        if k.startswith('self_'):
            for name in z:assert np.array_equal(z[name],arms['correct'][name])
    for g,ref in zip(study['groups'],native['groups'],strict=True):
        assert g['base']==dict(ids=ref['ids']['base'],logits=ref['logits']['base'],z=ref['z'])
    assert np.array_equal(arms['correct']['ids'][:,0],wanted[:,0])
    assert np.array_equal(arms['higher']['ids'][:,0],np.minimum(8,h+1)+15)
    assert np.array_equal(arms['lower']['ids'][:,0],np.maximum(1,h-1)+15)
    for label in ('lower','higher','correct','base'):
        # Compare row for row with the full sweep of supplied digits.
        for j in range(1,9):
            ix=arms[label]['ids'][:,0]==15+j
            for name,v in arms[label].items():
                assert np.array_equal(v[ix],arms['digit'+str(j)][name][ix])
    clean=(arms['base']['ids']==wanted).all(1)
    wrong=arms['base']['ids'][:,0]!=wanted[:,0]
    eligible=clean&(h>=2)&(h<=7)
    assert (arms['base']['z'][~wrong]==arms['correct']['z'][~wrong]).all()
    assert np.array_equal(arms['base']['ids'][~wrong],arms['correct']['ids'][~wrong])
    def suffix(k):return (arms[k]['ids'][:,1:]==wanted[:,1:]).all(1)
    direction=(arms['base']['ids'][:,0]-wanted[:,0])*(arms['base']['z']-arms['correct']['z'])
    result=dict(N=len(n),clean=count(clean),wrong=count(wrong),natural=count(eligible),
                wrong_agree=count(wrong&(direction>0)),wrong_tie=count(wrong&(direction==0)),
                whole={k:count(suffix(k)&wrong)for k in ('base','correct','correct_old','free_true')},
                responses={},scan={})
    c=result['responses']
    for label,stem in [('natural',''),('give','give_'),('restore','restore_')]:
        for kind in (['']if label=='natural'else ['_read','_all','_cell']):
            plus,minus=[arms[stem+d+kind]for d in ['higher','lower']]
            # The stored activation is always measured before a replacement.
            d=plus['z']-minus['z']
            slope=(plus['logits']-minus['logits'])@SLOPE
            y=plus['ids'][:,1]
            x=minus['ids'][:,1]
            active=eligible&(x>=15)&(x<=24)&(y>=15)&(y<=24)
            c[label+kind]=dict(rises=count(eligible&(d>0)),ties=count(eligible&(d==0)),mean=float(d[eligible].mean()),
                     falls=count(eligible&(slope<0)),slope=float(slope[eligible].mean()),
                     down=count(active&(y<x)),up=count(active&(y>x)),same=count(active&(y==x)),
                     other=count(eligible&~active))
    for offset in range(-7,8):
        z=np.zeros(len(n))
        for j in range(1,9):
            ix=h+offset==j
            z[ix]=arms['digit'+str(j)]['z'][ix]
        ix=clean&(h+offset>=1)&(h+offset<=8)
        result['scan'][offset]=dict(n=count(ix),mean=float(z[ix].mean()) if ix.any()else None)
    return result

def evaluate(table):
    t,d=[json.load(gzip.open(DATA/(k+'.json.gz')))for k in ('history','short')]
    assert t['meta']==d['meta']and t['channel']==d['first']==3533
    assert t['rows']==list(map(list,rows('native'))) and t['bs']==d['bs']
    output={}
    values=[]
    names=dict(natural='Change token',give_read='Give three heads',give_all='Give all heads',
               give_cell='Give scalar',restore_read='Hold three heads',restore_all='Hold all heads',restore_cell='Hold scalar')
    for label in ('original','new','fresh'):
        q=output[label]=analyze(t['panels'][label],d['results'][label+'_native'])
        for k,n in names.items():
            x=q['responses'][k]
            display=['--','--']if k.endswith('_cell')else[x['rises'],f"{x['mean']:.2f}"]
            values.append([label.title(),n,q['natural'],*display,x['falls'],f"{x['slope']:.2f}",
                           x['down'],x['up'],x['same'],x['other']])
    table('history',values)
    (ROOT/'history.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    return output
