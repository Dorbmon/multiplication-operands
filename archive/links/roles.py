"""Hold the arithmetic inputs fixed, change the operator, and follow one digit."""
import sys,time
import torch
from first import Model,Batch,compute,edit,ROOT,metadata,archive,triple,chunks,PAIR,ALL,NEW
from input_plan import panel
from circuit_test import codebook

def trials(s,cases,table):
    n,b,d=torch.tensor(cases,device='cuda').T
    recv=Batch(s,[(u,v) for u,v,w in cases])
    goal=Batch(s,[(u,w) for u,v,w in cases])
    y,k=compute(recv,keep=True)
    t,j=compute(goal,keep=True)
    vals=[p.values[:,:,goal.r].clone()for p in goal.past.layers]
    del goal
    yield 'clean',y
    yield 'target',t
    yield 'null',recv.run(edit(values=k['v']))
    layer=s.layers[0]
    plain=layer.mlp(layer.post_attention_layernorm(s.m.model.embed_tokens(d+15)))
    yield 'plain',compute(recv,plain)
    yield 'M0',compute(recv,j['mlp'])
    yield 'block',compute(recv,j['mlp'],read=k['v'])
    for i,v in enumerate(vals):
        yield 'v'+str(i),recv.run(lambda q,add:q.value_edge(add,v,ALL,layer=i))
    for name,hs in [('H7',(7,)),('H8',(8,)),('H78',PAIR),('other',tuple(h for h in ALL if h not in PAIR))]:
        yield name,recv.run(edit(values=j['v'],heads=hs))
    yield 'pre',recv.run(edit(values=j['v'],when='E'))
    yield 'late',recv.run(edit(values=j['v'],when='later'))
    yield 'mean',recv.run(edit(values=table[d-1]))
    yield 'fixed',recv.run(edit(values=table[d-1],heads=ALL))
    yield 'wrong',recv.run(edit(values=table[(d+2)%9]))

@torch.inference_mode()
def run(tag):
    spec=panel(tag)
    if tag=='mul':s=Model()
    else:s=Model(spec['prefix'],spec['op'])
    if tag=='mul':table=codebook(s)
    else:
        prefix=s.template
        s.template=s.t.encode(panel('mul')['prefix'],add_special_tokens=False)
        # Reset the literal source template as well, so the bank is always
        # the same arithmetic intervention irrespective of task.
        original=s.prefix,s.sep,s.operator
        s.prefix=panel('mul')['prefix']
        s.sep=s.t.encode('*',add_special_tokens=False)
        s.operator='*'
        table=codebook(s)
        s.prefix,s.sep,s.operator=original
        s.template=prefix
        s.validated.clear()
    rows=triple('test')
    assert s.prefix==spec['prefix']and s.operator==spec['op']
    o=dict(meta=metadata(),task=tag,prefix=s.prefix,pairs=rows,bs=320,ids={},table=table.tolist())
    for j,c in enumerate(chunks(rows)):
        for k,y in trials(s,c,table):o['ids'].setdefault(k,[]).extend(y.tolist())
        print(tag,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    assert o['ids']['clean']==o['ids']['null']
    archive(ROOT/'data'/('role_'+tag+'.json.gz'),o)
if __name__=='__main__':
    for k in sys.argv[1:] or ['mul','add','sub']:run(k)
