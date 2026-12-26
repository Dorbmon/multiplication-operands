"""Block-local timing, interruption, and rescue on the previous paired panel."""
import json,itertools,time
import torch
from engine import (Model, Batch, ROOT, ALL, PAIR, archive, diff, edit, idx,
                    mask_positions, metadata, row_values)

def cases():
    return json.loads((ROOT.parent/'extension/0_mul.json').read_text())['cases']

def get_panel(model):
    cs=cases()
    jobs=[(tuple(c['base']),tuple(d),tuple(c['local'])) for c in cs for d in c['donors']]
    facts=list(itertools.product(range(1,10),repeat=2))
    values=model.bank(facts)
    f,d,l=zip(*jobs)
    donor=idx(values,[facts.index(x) for x in d])
    local=idx(values,[facts.index(x) for x in l])
    return cs,Batch(model,list(f)),donor,local

def start(b,delta=None):
    store={}
    def record(batch,add):
        if batch.i==0:
            if delta is not None:batch.intervene(add,'15',delta)
            def keep(m,a,h):
                store['R']=h[:,0].view(-1,2,64).clone()
            add(batch.layers[16].self_attn.v_proj,keep)
    return b.run(record),store['R']

@torch.inference_mode()
def run():
    model=Model()
    cs,b,donor,local=get_panel(model)
    delta=diff(donor,local)
    clean,v0=start(b)
    early,v1=start(b,delta['15'])
    donor_v=row_values(donor)
    fn=ROOT/'data'/'boundary.json.gz'
    out=dict(meta=metadata(),cases=cs,arms={'clean':clean.tolist(),'15':early.tolist()})
    old=json.loads((ROOT.parent/'extension/gpu_trace.json').read_text())
    for k,y in [('clean',clean),('15',early)]:
        ref=old['clean' if k=='clean' else 'scan']
        if k!='clean':ref=ref[k]
        print(k,'old diff',sum(a!=b['ids'] for a,b in zip(y.tolist(),ref[0])))
    def test(key,action):
        y=b.run(action)
        out['arms'][key]=y.tolist()
        print(key,round(time.time(),2),flush=True)
        if len(out['arms'])%10==0:archive(fn,out)
        return y
    assert torch.equal(test('zero',edit('A',torch.zeros_like(delta['15']))),clean)
    assert torch.equal(test('identity',edit(values=v0,heads=ALL)),clean)
    for k in ['15','A','16']:
        if k!='15':test(k,edit(k,delta[k]))
        for pos in ['R','E']:
            test(k+pos,edit(k,mask_positions(delta[k],pos)))
    for k in ['A','16']:
        test('delay'+k,edit(k,delta['15']))
        for hs,heads in [('7',(7,)),('8',(8,)),('78',PAIR),('all',ALL)]:
            test(f'delay{k}_v{hs}',edit(k,delta['15'],v1,heads))
            test(f'refit{k}_v{hs}',edit(k,delta[k],v1,heads))
    group=[('7',(7,)),('8',(8,)),('78',PAIR),('all',ALL),('other',tuple(h for h in ALL if h not in PAIR))]
    for hs,heads in group:
        for label,v,site in [('restore',v0,'15'),('supply',v1,None),('donor',donor_v,None)]:
            for when in ['all','E','later']:
                test(f'{label}_{hs}_{when}',edit(site,delta['15'],v,heads,when))
    for h in ALL:
        if h not in PAIR:
            test(f'restore_{h}_all',edit('15',delta['15'],v0,(h,)))
            test(f'donor_{h}_all',edit(values=donor_v,heads=(h,)))
    test('same_b_other_left',edit(values=row_values(local),heads=PAIR))
    base=[[n,d] for (n,b0),c in [(c['base'],c) for c in cs] for _,d in c['donors']]
    correct=Batch(model,base)
    out['arms']['natural']=correct.run().tolist()
    # Intervention that changes the corresponding shared value group at its
    # source, including the query at R. This is distinct from our edge edit.
    def group_edit(batch,add):
        def hook(m,a,h):
            y=h.clone()
            y[:,0,64:]=donor_v[:,1]
            return y
        if batch.i==0:add(batch.layers[16].self_attn.v_proj,hook)
    test('group_source',group_edit)
    archive(fn,out)

if __name__=='__main__':run()
