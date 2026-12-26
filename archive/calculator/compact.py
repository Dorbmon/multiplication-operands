"""Greedy selection of the T,U,R source connections at block 16."""
import sys,time,torch
from upper import Upper,ROOT,Model,prepare,metadata,archive
from plan import grid,ALL
from compact_plan import search,compact,hits
from evaluate import chunks

def predict(exp,rows,bs,**kw):
    return [y for part in chunks(rows,bs)for y in exp.run(torch.tensor(part,device='cuda'),**kw).tolist()]

@torch.inference_mode()
def main(bs):
    s=Model()
    engine=Upper(s,prepare(s))
    dev=grid('dev')
    result=dict(meta=metadata(),bs=bs,dev=dev,base=predict(engine,dev,bs,inputs={16:ALL}),steps=[])
    def trial(j,label,group):
        if len(result['steps'])==j:
            print('step',j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
            result['steps'].append({})
        z=predict(engine,dev,bs,inputs={16:group})
        result['steps'][j][label]=z
        return z
    sets,path=search(dev,result['base'],trial)
    print('selected',sets,flush=True)
    result.update(selected=sets,path=path,test=grid('test'),plans=compact(sets),ids={})
    for label,plan in result['plans'].items():
        z=predict(engine,result['test'],bs,**plan)
        result['ids'][label]=z
        print('test',label,len(hits(result['test'],z)),time.ctime(),flush=True)
    archive(ROOT/'data'/'compact.json.gz',result)
if __name__=='__main__':main(int(sys.argv[1]))
