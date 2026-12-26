"""Greedy production at length changes. No teacher-forced digit input."""
import time
import torch
from run import Query, Batch, Model, metadata, archive, codebook
from engine import ALL, PAIR
from length_plan import examples, load, DATA, TAGS, PROMPTS, specs
from set_plan import test as site_sets

def baseline(b):
    states={}
    def take(batch,add):
        if batch.i==0:
            def save(m,a,h):
                states['mlp']=h[:,0].clone()
            add(batch.layers[0].mlp,save)
    y=b.run(take,steps=4)
    states['values']=b.past.layers[16].values[:,:,b.r].clone()
    return y,states

def edits(b,values=None,heads=PAIR,when='all',first=None):
    def configure(batch,add):
        if first is not None and batch.i==0:
            def change(m,a,h):
                z=h.clone()
                z[:,0]=first
                return z
            add(batch.layers[0].mlp,change)
        if values is not None:batch.value_edge(add,values,heads,when)
    return b.run(configure,steps=4)

def build(s,book,rows,shared,multi):
    orig=[(n,b) for n,b,m,d in rows]
    dest=[(m,d) for n,b,m,d in rows]
    assert all(n==m for n,b,m,d in rows)
    base=Batch(s,orig)
    clean,start=baseline(base)
    goal,end=baseline(Batch(s,dest))
    ids=dict(clean=clean,target=goal)
    code=book[[d-1 for n,b,m,d in rows]]
    for key,values in [('mean',code),('donor',end['values'])]:
        for tag,h,w in [('7',(7,),'all'),('8',(8,),'all'),('pair',PAIR,'all'),
                        ('heads',ALL,'all'),('prompt',PAIR,'E'),('later',PAIR,'later')]:
            ids[key+'_'+tag]=edits(base,values,h,w)
    ids['M0']=edits(base,first=end['mlp'])
    for k,h in [('pair',PAIR),('heads',ALL)]:
        for w in ('all',2):
            ids[f'M0_old_{k}_{w}']=edits(base,start['values'],h,w,end['mlp'])
    ids['self']=edits(base,start['values'],ALL,'all',start['mlp'])
    assert torch.equal(ids['clean'],ids['self'])
    del base
    hist=ids['mean_pair'][:,:2]
    src=Query(s,dest,hist)
    q=Query(s,orig,hist,code)
    def probe(key,sites=(),heads=None,mode='kv',src=src):
        b=q.batch
        b.i=2
        z=q.decide(src,sites,mode,heads)
        current=torch.as_tensor(z['pred'],device='cuda')[:,None]
        b.i=3
        following=b.step(current,q.config).argmax(-1,keepdim=True)
        ids[key]=torch.cat([hist,current,following],1)
    site=[shared['pair']['site']]
    heads=shared['pair']['heads']
    probe('repeat')
    probe('identity',specs('right'),src=q)
    assert torch.equal(ids['repeat'],ids['identity']) and torch.equal(ids['mean_pair'],ids['repeat'])
    for k in ('v','k','kv'):probe('site_'+k,site,mode=k)
    probe('chosen',site,heads=heads)
    probe('rest',site,heads=[h for h in ALL if h not in heads])
    for h in heads:probe('head'+str(h),site,heads=[h])
    for letters in ('R','E','F','RE','RF','EF','REF'):
        probe('all_'+letters,[(j,p)for j,p in specs('right') if p in letters])
    for name in ('grouped','chosen'):
        probe('matched_'+name,[(j,p)for j,p in site_sets(multi)[name]if p in 'REF'])
    return {k:v.tolist()for k,v in ids.items()}

@torch.inference_mode()
def main(bs=180):
    s=Model()
    book=codebook(s)
    selected=load('original_right_heads')['chosen']
    multi=load('sets_dev')['chosen']
    cases=examples('right','test')
    for tag,prefix in zip(TAGS,PROMPTS):
        if tag=='alternate':
            del s
            s=Model(prefix)
        o=dict(meta=metadata(),tag=tag,prefix=prefix,rows=cases,bs=bs,
               right=selected,matched=multi,ids={})
        for i in range(0,len(cases),bs):
            for k,val in build(s,book,cases[i:i+bs],selected,multi).items():
                o['ids'].setdefault(k,[]).extend(val)
            print(tag,i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        archive(DATA/('free_'+tag+'.json.gz'),o)
if __name__=='__main__':
    main()
