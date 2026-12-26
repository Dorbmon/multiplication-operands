"""Cross head-specific attention weights and value projections at block 16."""
import sys,time
import torch
from first import ROOT,Model,Batch,archive,metadata,chunks,triple,edit,plus
from factor_plan import prefix,edits,TASKS
from input_plan import panel
from circuit_test import codebook

def compare(s,rows,table):
    b=Batch(s,[(n,x)for n,x,y in rows])
    alt=Batch(s,[(n,y)for n,x,y in rows])
    y=alt.run()
    v=alt.past.layers[16].values[:,:,b.r].clone()
    del alt
    record=[]
    def capture(batch,weights,h,cache):
        record.append(weights[:,7:9,b.r].float())
    ids={'clean':b.run(lambda b,add:b.value_edge(add,None,collect=capture)),'target':y}
    attention=torch.stack(record,dim=1)
    base=b.past.layers[16].values[:,:,b.r].clone()
    dv=v[:,1].float()-base[:,1].float()
    weight=s.layers[16].self_attn.o_proj.weight.float()
    z=torch.stack([dv@weight[:,64*i:64*(i+1)].T for i in (7,8)],dim=1)
    lengths=torch.linalg.vector_norm(z,dim=-1)
    assert torch.all(lengths>0)
    cos=torch.nn.functional.cosine_similarity(z[:,0],z[:,1],dim=-1)
    ids['sham']=b.run(edit(values=base))
    assert torch.equal(ids['clean'],ids['sham'])
    ids['both']=b.run(edit(values=v))
    ids['mean']=b.run(edit(values=table[[d-1 for _,_,d in rows]]))
    for label,(dest,src,norm) in edits().items():
        def move(batch,weights,h,cache):
            if src is None:
                a=6./lengths[:,dest-7] if norm else torch.ones_like(lengths[:,0])
            else:
                a=weights[:,src,b.r]
                if norm:a=a*(lengths[:,src-7]/lengths[:,dest-7])
            h[:,dest]=plus(h[:,dest],a[:,None]*dv)
        ids[label]=b.run(lambda b,add:b.value_edge(add,None,collect=move))
    return {k:v.tolist() for k,v in ids.items()},attention.tolist(),lengths.tolist(),cos.tolist()

@torch.inference_mode()
def main(tag,task):
    s=Model()
    table=codebook(s)
    if task!='mul' or tag!='native':
        del s
        s=Model(prefix(tag,task),panel(task)['op'])
    rows=triple('test')
    o=dict(meta=metadata(),task=task,mode=tag,prefix=s.prefix,edits=edits(),
           pairs=rows,ids={},attention=[],lengths=[],cos=[],table=table.tolist())
    for j,part in enumerate(chunks(rows)):
        ids,a,l,c=compare(s,part,table)
        for k,v in ids.items():o['ids'].setdefault(k,[]).extend(v)
        o['attention'].extend(a)
        o['lengths'].extend(l)
        o['cos'].extend(c)
        print(tag,task,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(ROOT/'data'/f'factor_{tag}_{task}.json.gz',o)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
