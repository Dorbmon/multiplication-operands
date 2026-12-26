"""Rebuild stopping screens, forward selections, control comparisons and tables."""
import json, sys
import numpy as np
from length_plan import (ROOT,DATA,TAGS,PROMPTS,FIXED,examples,match,load,eligible,measures,encode,
                         choose,pick_heads,arm,ranking,specs,SITES)
import set_plan

def count(x):return int(np.count_nonzero(x))

def table(name,rows):
    (ROOT.parent/'tables'/('stop_'+name+'.tex')).write_text(
        ''.join(' & '.join(map(str,r))+r' \\'+'\n'for r in rows))

def verify(o,tag,task,split):
    assert o['prefix']==PROMPTS[TAGS.index(tag)] and o['tag']==tag
    assert o['meta']['model']=='Qwen/Qwen2.5-0.5B' and o['meta']['dtype']=='torch.bfloat16'
    assert o['rows']==[list(x)for x in examples(task,split)]
    n,b,m,d=np.array(o['rows']).T
    assert np.all((n*b<100)!=(m*d<100))
    if task=='matched':
        assert (encode(n*b)[:,:2]==encode(m*d)[:,:2]).all()
    else:
        assert (n==m).all()and (b!=d).all()

def compare(a,b,cluster,ok):
    diff=a[ok].astype(int)-b[ok].astype(int)
    names,ix=np.unique(cluster[ok],return_inverse=True)
    group=np.bincount(ix,weights=diff)
    sizes=np.bincount(ix)
    w=np.random.default_rng(9713).multinomial(len(names),np.ones(len(names))/len(names),10000)
    return dict(gain=count(diff>0),loss=count(diff<0),clusters=len(names),
                positive=count(group>0),negative=count(group<0),
                interval=np.quantile((w@group)/(w@sizes),[.025,.975]).tolist())

def analyze(o,task):
    ok=eligible(o)
    n,b,m,d=np.array(o['rows']).T
    up=m*d>=100
    p=o['predictions']
    clusters=n if task=='right'else np.minimum(n*b,m*d)
    data=dict(eligible=count(ok),N=len(ok),up=count(ok&up),down=count(ok&~up),
              asymmetry=count(ok[:len(ok)//2]!=ok[len(ok)//2:]),arms={},comparisons={})
    values={}
    for k,a in p.items():
        length,exact,margin=values[k]=measures(a,m*d)
        data['arms'][k]=dict(length=count(ok&length),exact=count(ok&exact),margin=float(margin[ok].mean()),
                             up=count(ok&up&length),digit=count(ok&up&exact),down=count(ok&~up&length),
                             raw=count(length),raw_exact=count(exact))
        if k=='target':
            assert (length[ok]&exact[ok]).all()
        if k=='base'and task=='matched':
            assert not length[ok].any()
    for k in ['base_all_heads','pair_all_heads','pair_chosen','pair_v','pair_k','chosen','grouped','remaining']:
        if k not in p:continue
        orig='pair'if k.startswith('pair')else'base'
        data['comparisons'][k]=compare(values[k][0],values[orig][0],clusters,ok)
    return data

def screen(task):
    groups=['base','pair']if task=='right'else['base']
    scan,heads=[load('original_'+task+'_'+s)for s in ['scan','heads']]
    for o in (scan,heads):
        verify(o,'original',task,'dev')
    assert heads['selection']==scan['chosen']
    assert all(scan[k]==heads[k] for k in ('rows','base','alt'))
    p=scan['predictions']
    c=heads['predictions']
    assert p['base_all']==p['target']==c['target']
    for g in groups:
        assert p[g]==p[g+'_identity']==c[g]
        site=choose(scan,task,g)
        assert scan['chosen'][g]['site']==site
        assert c[g+'_all_heads']==p[arm(g,*site)]
        assert heads['chosen'][g]==dict(site=site,heads=pick_heads(heads,g))
        assert all(arm(g,j,u)in p for j,u in specs(task))
    d=dict(chosen=heads['chosen'],scan=analyze(scan,task),heads=analyze(heads,task),test={})
    for tag in TAGS:
        o=load(tag+'_'+task+'_test')
        verify(o,tag,task,'test')
        p=o['predictions']
        assert o['selection']==o['chosen']==d['chosen'] and p['base_all']==p['target']
        for g in groups:
            assert p[g]==p[g+'_identity'] and p[g+'_all_heads']==p[arm(g,*d['chosen'][g]['site'])]
            assert all(g+'_head_'+str(h)in p for h in range(14))
        d['test'][tag]=analyze(o,task)
    return d

def multiple():
    a=load('sets_dev')
    verify(a,'original','matched','dev')
    p=a['predictions']
    seen=set(set_plan.scan())
    assert p['bits0']==p['base']==p['identity'] and p['bits63']==p['all']==p['target']
    def access(k,sites):
        assert k in p and k not in seen
        seen.add(k)
    choice=set_plan.search(a,access)
    assert json.loads(json.dumps(choice))==a['chosen']
    seen|=set(set_plan.test(choice))|{'base','identity','target','all','v','k'}
    seen|={f'fixed{i}'for i in range(4)}|{f'mlp{i}'for i in range(24)}
    assert seen==set(p)
    d=dict(chosen=a['chosen'],dev=analyze(a,'matched'),test={})
    for tag in TAGS:
        t=load('sets_'+tag)
        verify(t,tag,'matched','test')
        ref=load(tag+'_matched_test')
        assert t['chosen']==a['chosen'] and t['rows']==ref['rows']
        for name in ('base','alt'):assert t[name]==ref[name]
        c=t['predictions']
        assert c['base']==c['identity']==ref['predictions']['base']
        assert c['target']==c['all']==ref['predictions']['target']
        d['test'][tag]=analyze(t,'matched')
        n,b,m,e=np.asarray(t['rows']).T
        up=m*e>=100
        ok=eligible(t)
        for j,(u,v)in enumerate(FIXED):
            # Exclude accidental matches to the two shared digits.
            active=(np.minimum(n*b,m*e)!=int(str(u*v)[:2]))&ok
            length,exact,delta=measures(c['fixed'+str(j)],m*e)
            k=d['test'][tag]['arms']['fixed'+str(j)]
            for label,test in [('agree',up==(u*v>=100)),('oppose',up!=(u*v>=100))]:
                x=active&test
                k[label]=[count(x),count(length&x),count(exact&x)]
    return d

def production(tag):
    a=load('free_'+tag)
    verify(a,tag,'right','test')
    ref=load(tag+'_right_test')
    ids=a['ids']
    assert a['right']==ref['chosen'] and a['matched']==load('sets_dev')['chosen']
    assert ids['clean']==ids['self']==ref['base']and ids['target']==ref['alt']
    assert ids['mean_pair']==ids['repeat']==ids['identity']
    n,b,m,d=np.asarray(a['rows']).T
    up=m*d>=100
    ok=eligible(ref)
    active=match(ids['mean_pair'],m*d)
    first=(np.array(ids['mean_pair'])[:,:2]==encode(m*d)[:,:2]).all(1)
    cond=(np.array(ids['mean_pair'])[:,2]==np.array(ref['predictions']['pair']['pred']))
    assert cond[first].all()
    hit={k:match(y,m*d)for k,y in ids.items()}
    r=dict(eligible=count(ok),N=len(ok),up=count(ok&up),down=count(ok&~up),
           history=count(first&ok),arms={},comparisons={})
    for key,y in ids.items():
        true=hit[key]
        x=np.asarray(y)
        assert ((x>=0)&(x<151936)).all() and x.shape==(len(n),4)
        if key.startswith(('site_','all_','matched_','head'))or key in ('chosen','rest'):
            assert (x[:,:2]==np.asarray(ids['mean_pair'])[:,:2]).all()
            assert (first[true]).all()
        before=(x[:,:2]==encode(m*d)[:,:2]).all(1)
        digs=(x>=15)&(x<=24)
        short=digs[:,0]&digs[:,1]&(x[:,2]==198)
        long=digs[:,0]&digs[:,1]&digs[:,2]&(x[:,3]==198)
        k=r['arms'][key]=dict(exact=count(ok&true),up=count(ok&up&true),down=count(ok&~up&true),
              old=count(ok&match(y,n*b)),raw=count(true),first=count(before&ok),
              right_length=count(ok&np.where(up,long,short)),wrong_length=count(ok&np.where(up,short,long)),
              other=count(ok&~short&~long))
        assert k['right_length']+k['wrong_length']+k['other']==count(ok)
        assert k['right_length']>=k['exact'] and k['wrong_length']>=k['old']
        if key in ('site_kv','chosen','all_REF','M0','donor_pair','matched_chosen','M0_old_pair_2'):
            r['comparisons'][key]=compare(true,active,n,ok)
    return r

def query_values(k,x):
    v=x['arms'][k]
    return [v['length'],v['up'],v['digit'],v['down'],f"{v['margin']:.2f}",v['raw']]

def join(names,results,row):
    return [[label]+sum([row(k,results[tag])for tag in TAGS],[])for k,label in names.items()]

def write(d):
    select=[]
    sites=[]
    for task,task_label in [('matched','Matched'),('right','Same left')]:
        q=d[task]
        for g,choice in q['chosen'].items():
            label=task_label+(' + pair'if g=='pair'else'')
            j,p=choice['site']
            h=choice['heads']
            for step,what,k in [('scan','No cache edit',g),('scan',str(j)+' '+p,arm(g,j,p)),
                                ('heads','Key',g+'_k'),('heads','Value',g+'_v')]+[
                                ('heads',f'Head {i}',g+'_head_'+str(i))for i in h]:
                select.append([label,what,q[step]['eligible']]+query_values(k,q[step]))
            names={g:label,g+'_all_heads':'Both K,V',g+'_k':'Key',g+'_v':'Value'}
            names.update({g+'_head_'+str(i):f'H{i}'for i in h})
            names.update({g+'_chosen':'Top two',g+'_rest':'Others',g+'_all':'All sites'})
            sites+=join(names,q['test'],query_values)
    table('dev',select)
    table('sites',sites)
    if 'sets'in d:
        a=d['sets']
        choice=a['chosen']
        seq=[]
        for s,hit in choice['steps']:
            assert hit==a['dev']['arms'][s]['length']
            seq.append([s.replace('_',' '),a['dev']['eligible']]+query_values(s,a['dev']))
        table('seq',seq)
        names=dict(base='Original',grouped='Before pruning',chosen='Selected',remaining='Complement',
                   k='Keys only',v='Values only',all='All sites')
        names['mlp'+str(choice['mlp'])]='M'+str(choice['mlp'])
        for j in sorted(choice['order']):names['minus'+str(j)]='Omit block '+str(j)
        for t in set_plan.TOKENS:
            names['class'+t]=t+' only'
            names['without'+t]='Omit '+t
        for j,(n,b)in enumerate(FIXED):names['fixed'+str(j)]='Fixed $'+str(n)+r'\times '+str(b)+'$'
        table('sets',join(names,a['test'],query_values))
    if 'free'in d:
        names={'clean':'Original','target':'Target'}
        for prefix,description in [('mean','Mean'),('donor','Donor')]:
            for k,label in [('7','H7'),('8','H8'),('pair','pair'),('heads','all'),('prompt','prompt'),('later','later')]:
                names[prefix+'_'+k]=description+' '+label
        names['M0']='M0'
        for h in ['pair','heads']:
            for w,stop in [('all','always'),(2,'once')]:
                names[f'M0_old_{h}_{w}']='Revert '+('all'if h=='heads'else h)+', '+stop
        names.update(site_kv='Site',site_v='Value',site_k='Key',chosen='Top two',rest='Others')
        for h in d['right']['chosen']['pair']['heads']:names['head'+str(h)]='H'+str(h)
        for c in ('R','E','F','RE','RF','EF','REF'):names['all_'+c]=c+' at all layers'
        names.update(matched_grouped='Matched blocks',matched_chosen='Matched set')
        def row(k,r):
            y=r['arms'][k]
            return [y[t]for t in ['exact','up','down','first','wrong_length','other','raw']]
        table('free',join(names,d['free'],row))

def main(partial=False):
    results={task:screen(task)for task in SITES}
    if not partial or (DATA/'sets_alternate.json.gz').is_file():
        results['sets']=multiple()
        print(results['sets']['chosen'])
    if not partial or (DATA/'free_alternate.json.gz').is_file():
        results['free']={tag:production(tag)for tag in TAGS}
    for k,q in results.items():
        for t,data in (q['test']if k!='free'else q).items():
            print(k,t,data['eligible'],data['up'],{arm:v.get('length',v['exact'])for arm,v in data['arms'].items()
                   if arm in ('base_all_heads','pair_all_heads','chosen','grouped','remaining','mean_pair','site_kv','M0')})
    write(results)
    (ROOT/'summary.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    main('--partial'in sys.argv)
