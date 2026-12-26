"""Free whole-answer generation on development and held-out left tens."""
import sys,time,torch
from upper import Upper,ROOT,Model,metadata,archive,prepare,fingerprint
from plan import grid,basic

def chunks(rows,bs):
    for i in range(0,len(rows),bs):
        yield rows[i:i+bs]

def hits(facts,pred):
    def check(x,p):
        target=[15+int(d)for d in str(p)]+[198]
        return x[:len(target)]==target
    a=[check(y,n*b)for (n,b),y in zip(facts,pred)]
    return sum(a),sum(int(v)for v,(n,b)in zip(a,facts)if n*b>=100)

def run(s,engine,split,bs):
    rows=grid(split)
    ids={'native':[],'validation':[]}
    for cases in chunks(rows,bs):
        y,z=engine.native(cases)
        ids['native'].extend(y.tolist())
        ids['validation'].extend(z.tolist())
    print('native',split,hits(rows,ids['native']),hits(rows,ids['validation']),
            sum(x!=y for x,y in zip(ids['native'],ids['validation'])),flush=True)
    for label,plan in basic().items():
        out=ids[label]=[]
        for cases in chunks(rows,bs):
            y=engine.run(torch.tensor(cases,device='cuda'),**plan)
            out.extend(y.tolist())
        print(split,label,hits(rows,out),time.ctime(),round(torch.cuda.max_memory_allocated()/2**30,3),flush=True)
    o=dict(meta=metadata(),prefix=s.prefix,rows=rows,development=grid('dev'),anchors=grid('background'),
           bs=bs,plans=basic(),ids=ids)
    archive(ROOT/'data'/f'upper_{split}.json.gz',o)

@torch.inference_mode()
def main(bs,splits):
    s=Model()
    print('start',time.ctime())
    engine=Upper(s,prepare(s))
    print('bank ready',time.ctime(),torch.cuda.max_memory_allocated()/2**30)
    for split in splits:run(s,engine,split,bs)

if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2:])
