"""Pin T at each block independently, measure the change delivered at U."""
import sys,time
import torch
from short_sequence import followup_model
from runtime import archive
from interchange import hooks
from batches import Resume
from inside_plan import SITES,transitions,scans,select,metrics

class Captured(Exception):pass
def att_source(att):return att.v_norm if hasattr(att,'v_norm') else att.v_proj

class Trace:
    def __init__(self,s,site,plans):
        self.s=s
        self.site=site
        self.plans=plans
        self.labels=['base','target']+list(plans)
        self.sources=[torch.tensor([int(i in v)for v in plans.values()],device='cuda')for i in range(site)]
    def group(self,t):return t.unflatten(0,(len(self.labels),self.n))
    def start(self,t,i):
        z=self.group(t.clone())
        z[2:,:,-2]=z[:2,:,-2].index_select(0,self.sources[i])
        return z.flatten(0,1)
    def install(self,add):
        for i in range(self.site):
            def hook(m,a,i=i):return (self.start(a[0],i),*a[1:])
            add(self.s.layers[i],hook,pre=True)
    def make(self,rows):
        s=self.s
        self.n=len(rows)
        def render(col):
            return torch.tensor([s.bos+s.encode(s.prefix+str(r[col]))for r in rows],device='cuda')
        ids=render(0).repeat(len(self.labels),1)
        q=self.group(ids)
        q[1]=render(1)
        assert ids.size(1)==s.r-1 and torch.equal(q[0,:,-1],q[1,:,-1])
        assert torch.all(q[0,:,-2]!=q[1,:,-2]) and torch.equal(q[0,:,:-2],q[1,:,:-2])
        assert torch.equal(q[2:],q[:1].expand_as(q[2:]))
        return ids
    def vals(self,rows):
        ids=self.make(rows)
        found=[]
        def capture(m,a,h):
            found.append(self.group(h[:,-1].flatten(1)).contiguous())
            raise Captured()
        with hooks()as add:
            self.install(add)
            add(att_source(self.s.layers[self.site].self_attn),capture)
            try:self.s.m.model(ids,use_cache=False)
            except Captured:pass
        v,=found
        assert torch.equal(v[0],v[2])and torch.equal(v[1],v[3])
        return v.float()
    def run(self,rows):
        z=self.vals(rows)
        delta=z[1]-z[0]
        err=z[2:]-z[1:2]
        step=z[2:]-z[:1]
        outcomes=torch.stack([err.square().sum(-1),step.square().sum(-1),(step*delta).sum(-1)],-1).transpose(0,1)
        return dict(stats=outcomes.tolist(),delta=delta.square().sum(1).tolist(),values=z[:2].transpose(0,1).tolist())

def phase(s,tag,bs,exp,label,modules):
    rows=transitions(label)
    d=dict(meta=s.meta(),label=label,site=exp.site,bs=bs,rows=rows,plans=exp.plans,stats=[],delta=[],values=[])
    progress=Resume(tag+'_'+label,d,modules+['inside','inside_plan','fixed_plan'])
    for j in range(0,len(rows),bs):
        part=rows[j:j+bs]
        extended=part+[part[0]]*(bs-len(part))
        y=progress(j,lambda:exp.run(extended))
        for k,x in y.items():d[k].extend(x[:len(part)])
        if j%(bs*10)==0:print(tag,label,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    return d

@torch.inference_mode()
def main(key,bs):
    s=followup_model(key)
    site=SITES[key][0]
    exp=Trace(s,site,scans(site))
    out={}
    for label in ['dev','test']:
        d=phase(s,key+'_inside',bs,exp,label,[])
        out[label]=d
        if label=='dev':out['selected']=select(d)
        m=metrics(d)
        print(key,label,'selected',out['selected'],'only',m['one'+str(out['selected'])],'except',m['omit'+str(out['selected'])])
        print([round(m['one'+str(i)]['error'],4)for i in range(site)])
    archive(key+'_inside',out)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
