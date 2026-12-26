"""Offline verification of a bilinear approximation to the leading-digit choice."""
import gzip,json,sys
import numpy as np
from predict import load_rule,predict,scores
from factors import Rule,DATA,ROOT,SITES,PROMPTS,BACKGROUNDS,TRAIN,grid,name,load,SIZES,SEEDS

def count(x):return int(np.count_nonzero(x))

def packed(t):return gzip.compress(json.dumps(t,separators=(',',':'),allow_nan=False).encode(),mtime=0)

def measure(label,key,order,save_rule):
    obj=Rule(label)
    assert len(order)==obj.size and np.array_equal(np.sort(order),np.arange(obj.size))
    evidence=load('merge_'+label)
    separate=load(label)
    assert evidence['meta']==separate['meta']
    assert evidence['grid']==separate['grid']==grid()
    assert evidence['site']==separate['site']==list(SITES[key])
    assert list(range(SITES[key][0],SITES[key][1]+1))==obj.blocks
    digits=obj.raw['digits']
    assert np.array_equal(evidence['meta']['digits'],digits)
    source=evidence['runs']['mean'][str(obj.blocks[-1])]
    ids=np.array(source['through']['direct'])
    joint=np.array(separate['runs']['pair']['results']['joint']['ids'])
    clean=np.asarray(separate['clean'])
    n,b=np.array(grid()).T
    p=n*b
    high=p>=100
    h=np.asarray([int(str(q)[0])for q in p])
    target=digits[h]
    assert count(high)==398 and not TRAIN[n-10].any()
    full=obj.score()
    assert np.allclose(full+obj.add,obj.rawadd+obj.score(raw=True),atol=1.e-8,rtol=1.e-9)
    index=n-10,b-1
    recon=(full+obj.add)[index]
    delta=np.abs(recon-obj.raw['sum_check'])
    assert delta.max()<1.e-3
    winner=digits[recon.argmax(1)]
    left,inv=np.unique(n[high],return_inverse=True)
    draws=np.random.default_rng(7719).multinomial(len(left),np.ones(len(left))/len(left),10000)
    size=draws@np.bincount(inv)
    def compare(x,y):
        a=(x==target).astype(int)-(y==target).astype(int)
        q=a[high]
        sample=(draws@np.bincount(inv,weights=q))/size
        return dict(wins=count(q>0),losses=count(q<0),diff=float(q.mean()),
                    interval=np.quantile(sample,[.025,.975]).tolist())
    def info(pred):
        assert pred.shape==target.shape
        v=pred==target
        return dict(hits=count(v&high),short=count(v&~high),all=count(v),
            vs_full=count((pred==winner)&high),vs_gpu=count((pred==ids)&high),
            vs_joint=count((pred==joint)&high),vs_native=count((pred==clean)&high),
            nondigit=count(~np.isin(pred,digits)&high),per_digit=[count(v&high&(h==i))for i in range(1,9)])
    chosen={}
    def record(k,x):
        z=x[index]
        assert z.shape==(len(p),10)and np.all(np.isfinite(z))
        values=digits[z.argmax(1)]
        true=z[np.arange(len(p)),h]
        z[np.arange(len(p)),h]=-np.inf
        chosen[k]=values
        reports[k]=dict(info(values),margin=float((true-z.max(1))[high].mean()))
    reports={}
    result=dict(blocks=obj.blocks,width=obj.width,support=[count(high&(h==i))for i in range(1,9)],
          errors=dict(max=float(delta.max()),rms=float(np.sqrt(np.mean(delta**2)))),
          labels=reports,native=info(clean),joint=info(joint),direct=info(ids),
          ranking=order[:1024].tolist(),example=[])
    record('raw',obj.rawadd)
    record('add',obj.add)
    record('all',obj.add+full)
    record('gate_l',obj.add+obj.score(direction=0))
    record('gate_r',obj.add+obj.score(direction=1))
    assert np.array_equal(chosen['all'],winner)
    for j in obj.blocks:
        a=(j-obj.blocks[0])*obj.width
        pos=np.arange(a,a+obj.width)
        raw_step=obj.score(pos,raw=True)
        assert np.max(np.abs(raw_step[index]-obj.raw['check'+str(j)]))<1.e-3
        change=obj.score(pos)
        record('only'+str(j),obj.add+change)
        record('drop'+str(j),obj.add+full-change)
        record('raw'+str(j),obj.rawadd+raw_step)
    record('last_two',obj.add+obj.score(np.arange(obj.size-2*obj.width,obj.size)))
    record('raw_last_two',obj.rawadd+obj.score(np.arange(obj.size-2*obj.width,obj.size),raw=True))
    lefts=np.arange(10,100)
    numbers=(lefts-lefts[TRAIN].mean())[:,None]*(np.arange(1,10)-5)[None,:]
    fit=numbers[TRAIN].reshape(-1)
    vector=fit@full[TRAIN].reshape(-1,10)/(fit@fit)
    estimate=numbers[:,:,None]*vector
    record('scalar',obj.add+estimate)
    result['scalar_energy']=float((estimate[TRAIN]**2).sum()/(full[TRAIN]**2).sum())
    result['kept']={}
    for k in SIZES:
        idx=order[:k]
        comp=obj.score(idx)
        record('keep'+str(k),obj.add+comp)
        record('omit'+str(k),obj.add+full-comp)
        result['kept'][str(k)]=np.bincount(idx//obj.width,minlength=len(obj.blocks)).tolist()
    result['random']={}
    for seed in SEEDS:
        idx=np.random.default_rng(seed).permutation(obj.size)
        values={}
        for k in SIZES:
            term=obj.score(idx[:k])
            y=digits[(obj.add+term)[index].argmax(1)]
            z=digits[(obj.add+full-term)[index].argmax(1)]
            values[str(k)]=[count((a==target)&high)for a in [y,z]]
        result['random'][str(seed)]=values
    result['contrasts']={k:compare(chosen['keep128'],v)for k,v in
         dict(add=chosen['add'],full=winner,scalar=chosen['scalar'],gpu=ids,joint=joint,native=clean).items()}
    for i in order[:16]:
        block,channel=obj.block(i)
        result['example'].append(dict(block=int(block),unit=channel,
             highest=int(obj.w[:,i].argmax()),lowest=int(obj.w[:,i].argmin())))
    if save_rule:
        doc=obj.dump(order,128)
        fname=ROOT/(key+'_rule.json.gz')
        doc.update(checkpoint=evidence['meta']['name'],revision=evidence['meta']['revision'],
                   source=label,task='leading digit only, among digits 0 through 9')
        fname.write_bytes(packed(doc))
        other=load_rule(key)
        assert other==doc
        # Test the stand-alone implementation across its entire input domain.
        for k,truth in [(0,obj.add),(32,obj.add+obj.score(order[:32])),(128,obj.add+obj.score(order[:128]))]:
            z=np.array([[scores(other,a,b,k)for b in range(1,10)]for a in range(10,100)])
            assert np.allclose(z,truth,atol=1.e-10,rtol=1.e-11)
            assert np.array_equal(z.argmax(2),truth.argmax(2))
            assert np.array_equal(chosen['add'if k==0 else'keep'+str(k)],digits[z[index].argmax(1)])
    return result

def save(stem,rows):
    p=ROOT.parent/'tables'/('rule_'+stem+'.tex')
    p.write_text(''.join(' & '.join(map(str,row))+r' \\'+'\n'for row in rows))

def tables(out):
    main=[]
    changes=[]
    spaces=[]
    select=[]
    groups=[]
    for key,x in out.items():
        m,p,a=key.split('_')
        title=['2.5'if m=='q25'else'3.5','O'if p=='original'else'F','24'if a=='small'else'86']
        z=x['labels']
        k=z['keep128']
        ci=x['contrasts']['add']
        main.append(title+[x[n]['hits']for n in ['native','joint','direct']]+[
              z[n]['hits']for n in ['all','raw','add','scalar','keep32','keep128','omit128']]+
              [k['vs_full'],k['short'],ci['wins'],ci['losses']])
        start=x['blocks'][0]
        sizes=x['width']*len(x['blocks'])
        changes.append(title+[sizes,z['gate_l']['hits'],z['gate_r']['hits'],z['last_two']['hits']]+[
             v for j in range(5)for v in (['--','--'] if j>=len(x['blocks']) else
             [z['only'+str(start+j)]['hits'],z['drop'+str(start+j)]['hits']])])
        if a=='small'and p=='original':
            for label,cat in [('Cases',x['support']),('Native',x['native']['per_digit']),
               ('Full',z['all']['per_digit']),('Add',z['add']['per_digit']),('128',k['per_digit'])]:
                groups.append([title[0],label,*cat])
            for d in SIZES:
                values=np.array([t[str(d)]for t in x['random'].values()])
                row=[title[0],d,z['keep'+str(d)]['hits'],z['omit'+str(d)]['hits'],
                     *[j for m in values.T for j in [int(m.min()),int(m.max())]]]
                select.append(row+x['kept'][str(d)]+['--']*(5-len(x['blocks'])))
    for d in SIZES:
        spaces.append([d,*[v for q in out.values()for v in [q['labels']['keep'+str(d)]['hits'],q['labels']['omit'+str(d)]['hits']]]])
    save('main',main)
    save('layers',changes)
    save('layersizes',select)
    save('sizes',spaces)
    save('digits',groups)

def main(partial):
    result={}
    for k in SITES:
        fit=name(k,'original','small')
        if partial and not (DATA/(fit+'.npz')).exists():continue
        order=Rule(fit).selection()
        for p in PROMPTS:
            for anchor in BACKGROUNDS:
                key=name(k,p,anchor)
                if partial and not (DATA/(key+'.npz')).exists():continue
                t=result[key]=measure(key,k,order,key==fit)
                print(key,t['direct']['hits'],[t['labels'][v]['hits']for v in
                        ('all','raw','add','scalar','keep32','keep128','omit128','last_two')],
                      [q['128'][0]for q in t['random'].values()],flush=True)
    if len(result)==8:tables(result)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main('--partial'in sys.argv)
