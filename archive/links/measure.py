"""Reconstruct both source and receiver tests from saved IDs on CPU."""
import json,gzip,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from recent.panel import continuations
import direction_report
import gain_report
import early_report
import first_report
import input_report
import role_report
import factor_report
from decomposition.panel import cases,facts,terms

def load(name,sub='links'):
    return json.load(gzip.open(ROOT.parent/sub/'data'/(name+'.json.gz')))

def answer(y):
    return np.array([[15+int(x) for x in str(v)]+[198] for v in y])

def table(name,rows):
    text=''.join(' & '.join(str(v) for v in row)+r' \\'+'\n' for row in rows)
    (ROOT.parent/'tables'/('links_'+name+'.tex')).write_text(text)

def ntrue(x):return int(x.sum())

def recalc(o,bounded=False):
    if not bounded:
        assert o['edges']==load('selection','circuit')['edges']
        assert o['pairs']==[list(t) for t in continuations('test')]
    n,b,d=np.array(o['pairs']).T
    expected=answer(n*d)
    original=answer(n*b)
    ids={k:np.asarray(y)[:,:4] for k,y in o['ids'].items()}
    assert all(v.shape==expected.shape for v in ids.values())
    if not bounded:
        assert np.array_equal(ids['clean'],ids['same'])
        assert all(np.all(y[:,0]==ids['clean'][:,0]) for k,y in ids.items() if k!='target')
    hits={k:(v==expected).all(1) for k,v in ids.items()}
    ok=(ids['clean']==original).all(1)&hits['target']
    shared=expected[:,0]==original[:,0]
    result=dict(n=ntrue(ok),total=len(n),shared=ntrue(shared&ok),n_left=len(set(n[ok])),arms={},comparisons={})
    for k,h in hits.items():
        result['arms'][k]=dict(correct=ntrue(h&ok),raw=ntrue(h),
              original=ntrue(ok&(ids[k]==original).all(1)),shared=ntrue(h&ok&shared),
              different=ntrue(h&ok&~shared),first=ntrue(ok&(ids[k][:,0]==expected[:,0])),
              first_two=ntrue(ok&(ids[k][:,:2]==expected[:,:2]).all(1)))
    pairs=[('both','R'),('both','E'),('graph','mean'),('graph_key','graph'),('graph_key','only20_key'),
           ('both','no_delta21'),('both','only_delta21')] if not bounded else [
           ('bounded','stack'),('bounded','free_reads'),('bounded','unrestricted'),
           ('bounded','only21'),('bounded','except21'),('bounded','triad_late')]
    for a,y in pairs:
        x=hits[a]
        z=hits[y]
        r=result['comparisons'][a+'-'+y]=dict(gain=ntrue(ok&x&~z),loss=ntrue(ok&~x&z),both=ntrue(ok&x&z))
        delta=x[ok].astype(int)-z[ok].astype(int)
        group=np.unique(n[ok],return_inverse=True)[1]
        count=np.bincount(group)
        change=np.bincount(group,weights=delta)
        sample=np.random.default_rng(1703).integers(0,len(count),size=(10000,len(count)))
        r['diff']=float(delta.mean())
        r['macro']=float((change/count).mean())
        r['resampling']=np.quantile(change[sample].sum(1)/count[sample].sum(1),[.025,.975]).tolist()
    return result

def terms_test():
    o=load('terms')
    assert o['facts']==[list(f) for f in facts()] and o['pairs']==[list(p) for p in cases(False)]
    n,b=np.asarray(o['facts']).T
    valid=(answer(n*b)==o['clean']).all(1)
    a,c=np.array(o['pairs']).T
    ok=valid[a]&valid[c]
    t,w=np.asarray([terms(*x) for x in o['facts']]).T
    y=np.stack([t[a]+w[a],t[c]+w[a],t[a]+w[c],t[c]+w[c]])%10+15
    assert np.all(np.diff(np.sort(y,axis=0),axis=0)>0)
    result=dict(n=ntrue(ok),total=len(ok),arms={})
    for arm,ids in o['ids'].items():
        result['arms'][arm]=dict(zip(('original','high','carry','both'),((y==ids)&ok).sum(1).tolist()))
    assert result['arms']['same']['original']==ntrue(ok)
    return result

def main(partial=False):
    data={'relay':recalc(load('relay')),'terms':terms_test()}
    def arms(r,names,columns):
        return [[names[k],*[r['arms'][k][h] for h in columns]] for k in names]
    table('relay',arms(data['relay'],{
        'R':'Right pair only','E':'Late triple only','both_pair':'Pair at each read','both':'Pair and triple',
        'all':'All heads','keys':'Keys only','all_kv':'Both K,V, all heads','e_key':'Pair, triple and E key',
        'mean':'Right mean only','mean_actual':'Mean and real E','graph':'Mean and graph E',
        'graph_key':'Also graph key','only20_key':'Only M20 in graph','dense_key':'All connections'},
          ('first_two','correct','raw')))
    table('paths',[[i,*[data['relay']['arms'][k+str(i)]['correct'] for k in ['only_delta','no_delta','miss']]] for i in range(16,22)])
    table('terms',arms(data['terms'],{'all':'All blocks, KV','both22':'Block 22, KV','K':'Keys','V':'Values','selected':'Triple V','rest':'Other V','selectedKV':'Triple KV'},('original','high','carry','both')))
    for tag in ['original','new']:
        if partial and not (ROOT/'data'/('bounded_'+tag+'.json.gz')).exists():continue
        t=load('bounded_'+tag)
        ref=load('temporal_'+('test' if tag=='original' else tag),'circuit')
        assert t['prefix']==ref['prefix'] and t['pairs']==ref['pairs'] and len(t['pairs'])==2510
        for k,q in [('clean','clean'),('target','target'),('stack','stack'),('unrestricted','full')]:
            assert t['ids'][k]==ref['arms'][q],(tag,k)
        if tag=='original':assert t['ids']['null']==t['ids']['clean']
        data[tag]=recalc(t,True)
    if 'new' in data:
        labels={'unrestricted':'Unrestricted','stack':'MLPs only','free_reads':'Three heads, all reads',
            'bounded':'E only, K and V','K':'E key only','V':'E value only',
            'only21':'E from M21 alone','except21':'E without M21',
            'triad':'H7,H8 and M20','triad_late':'Also E read','chain':'MLPs through 21'}
        table('bounded',[[label,*[data[tag]['arms'][k][h] for tag in ['original','new'] for h in ['correct','raw']]] for k,label in labels.items()])
    for key,r in data.items():print(key,r['n'],'/',r['total'])
    if not partial or (ROOT/'data/headspace.json.gz').exists():
        data['directions']=direction_report.analyze(load,table)
    if not partial or (ROOT/'data/gain.json.gz').exists():data['gain']=gain_report.analyze(load,table)
    if not partial or (ROOT/'data/scalar_new.json.gz').exists():data['scalar']=gain_report.path(load,table,data['gain']['chosen'])
    if not partial or ((ROOT/'data/early.json.gz').exists() and 'new'in load('early')):data['early']=early_report.analyze(load,table)
    if not partial or all((ROOT/'data'/('first_'+q+'.json.gz')).exists()for q in ['original','new','fp32']):data['first']=first_report.analyze(load,table)
    if not partial or all((ROOT/'data'/('input_'+q+'.json.gz')).exists()for q in input_report.TASKS):data['input']=input_report.analyze(load,table)
    if not partial or all((ROOT/'data'/('offset_'+q+'.json.gz')).exists()for q in input_report.TASKS):data['offset']=role_report.offsets(load,table)
    if not partial or all((ROOT/'data'/('role_'+q+'.json.gz')).exists()for q in ['mul','add','sub']):data['roles']=role_report.roles(load,table)
    data['factor']={}
    for tag in ['native','mixed','2','3']:
        if not partial or all((ROOT/'data'/f'factor_{tag}_{k}.json.gz').exists()for k in (['mul','add']if tag=='3'else ['mul','add','sub'])):
            data['factor'][tag]=factor_report.score(load,tag)
    if data['factor']:factor_report.save(data['factor'],table)
    (ROOT/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main('--partial' in sys.argv)
