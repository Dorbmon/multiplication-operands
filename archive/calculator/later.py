"""Keep an experimentally selected subset of late heads and MLPs live."""
import torch,time,sys,gzip,json
from upper import Upper,ROOT,Model,prepare,archive,metadata
from later_plan import LATE,head_search,mlp_search,tests,layers
from plan import grid,LAYERS,histories
from compact import predict
from compact_plan import hits

def read(label):
    return json.load(gzip.open(ROOT/'data'/f'{label}.json.gz'))

class Restricted(Upper):
    def __init__(self,s,bank,bs):
        super().__init__(s,bank)
        self.chosen=tuple(map(tuple,read('compact')['selected']['r90']))
        self.constant={}
        # The states for the last of the four positions are sufficient
        # to index every possible shorter prefix in the same batch.
        ref={}
        def collect(kind,i,step,y):
            if kind=='kv' or (kind=='a' and i==16):return
            ref.setdefault((kind,i,step),[]).append(y.clone())
        grid3=histories(3)
        pad=grid3+[grid3[0]]*((-len(grid3))%bs)
        for j in range(0,len(pad),bs):
            force=torch.tensor([(*r,198)for r in pad[j:j+bs]],device='cuda')
            self.run(torch.tensor([[11,2]],device='cuda').expand(bs,-1),{},observe=collect,force=force)
        for key,t in ref.items():
            step=key[-1]
            y=torch.cat(t)[:1000].unflatten(0,(10**step,-1))
            assert torch.equal(y,y[:,:1].expand_as(y))
            x=y[:,0].clone()
            self.constant[('history',*key)]=x
            self.constant[('token',*key)]=x.float().unflatten(0,(-1,10 if step else 1)).mean(0).bfloat16()
            self.constant[('average',*key)]=x.float().mean(0,keepdim=True).bfloat16()
    def query(self,rows,step,history,slots):
        self.history=history
        return super().query(rows,step,history,slots)
    def background(self,kind,i,step):
        z=self.constant[(self.mode,kind,i,step)]
        if z.size(0)==1:return z.expand(len(self.history),*z.shape[1:])
        idx=self.history if self.mode=='history'else self.history%10
        return z.index_select(0,idx)
    def receive(self,kind,i,step,y):
        if kind=='m':
            if i in self.active:return y
            return self.background(kind,i,step)
        if kind!='a' or i==16:return y
        hs=self.heads.get(i,())
        if len(hs)==14:return y
        base=self.background(kind,i,step)
        if not hs:return base
        z=base.clone()
        k=self.index(hs)
        z[:,k]=y[:,k]
        return z
    def restrict(self,rows,bs,heads,active=LAYERS,mode='history'):
        self.heads={i:tuple(h for j,h in heads if j==i)for i in LAYERS[1:]}
        self.active=active
        self.mode=mode
        return predict(self,rows,bs,inputs={16:self.chosen},receive=self.receive)

@torch.inference_mode()
def main(bs):
    s=Model()
    x=Restricted(s,prepare(s),bs)
    dev=grid('dev')
    full=x.restrict(dev,bs,LATE)
    start=x.restrict(dev,bs,())
    o=dict(meta=metadata(),bs=bs,full=full,start=start,reads=x.chosen,steps=[],subsets=[],ids={})
    print('Baseline',len(hits(dev,full)),len(hits(dev,start)),flush=True)
    def trial(j,name,heads):
        if j==len(o['steps']):
            print('Adding to',j,heads[:-1],time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
            o['steps'].append({})
        z=x.restrict(dev,bs,heads)
        o['steps'][j][name]=z
        return z
    chosen,path=head_search(dev,full,start,trial)
    o.update(chosen=chosen,history=path)
    print('Late heads',path,flush=True)
    for mask in range(256):
        o['subsets'].append(x.restrict(dev,bs,chosen,layers(mask)))
        if mask%32==0:print(mask,time.ctime(),flush=True)
    best,stats=mlp_search(dev,o['subsets'])
    print('MLPs',best,layers(best),stats[best],time.ctime(),flush=True)
    o['mask']=best
    o['plans']=tests(chosen,best)
    rows=grid('test')
    for name,p in o['plans'].items():
        z=x.restrict(rows,bs,**p)
        print(name,len(hits(rows,z)),time.ctime(),flush=True)
        o['ids'][name]=z
    archive(ROOT/'data'/'later.json.gz',o)

if __name__=='__main__':main(int(sys.argv[1]))
