"""Deliver one reconstructed units value to the left-operand panel."""
import time,sys
import torch
from short_sequence import followup_model
from runtime import archive
from interchange import hooks
from batches import Resume
from left_plan import four,panel
from route_parts import unpack,plans,two,load
from inside import att_source

class Use:
    def __init__(self,s):
        self.s=s
        q=load(s.key+'_routes_inside')
        o=q['test']
        self.plans=o['plans']
        self.site=o['site']
        assert o['meta']==s.meta()and self.plans==plans(self.site,two(s.key))
        self.names=['B','X','Y','J','sham','actual','pair']+list(self.plans)
        self.ix={tuple(r):i for i,r in enumerate(o['rows'])}
        self.table=torch.from_numpy(unpack(o)).to('cuda',dtype=torch.bfloat16)
    def group(self,x):return x.unflatten(0,(len(self.names),self.n))
    def source(self,h):
        z=self.group(h.clone())
        original=z.shape
        u=self.s.r-2
        y=z.flatten(3)
        y[4,:,u]=y[0,:,u]
        y[5,:,u]=y[1,:,u]
        y[6,:,u-1:u+1]=y[1,:,u-1:u+1]
        y[7:,:,u]=self.active[:,2:].transpose(0,1)
        if self.first:
            self.error=(y[:2,:,u].float()-self.active[:,:2].transpose(0,1).float()).square().sum(-1).T.tolist()
        return y.view(original).flatten(0,1)
    def attention(self,x):
        z=self.group(x.clone())
        z[4:,:,:self.s.e]=z[:1,:,:self.s.e]
        return (z.flatten(0,1),)
    def run(self,part):
        s=self.s
        self.n=len(part)
        p=[four(*row)for row in part]
        self.active=self.table[[self.ix[(r[0][0],r[1][0])]for r in p]]
        prompts=[s.batch(u)for u in zip(*p)]
        x=prompts[0].repeat(len(self.names),1)
        self.group(x)[:4]=torch.stack(prompts)
        assert torch.equal(self.group(x)[4:],prompts[0].expand_as(self.group(x)[4:]))
        att=s.layers[self.site].self_attn
        with hooks()as add:
            add(att_source(att),lambda m,a,h:self.source(h))
            add(att.o_proj,lambda m,a:self.attention(a[0]),pre=True)
            for j in range(4):
                self.first=j==0
                y=s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1].argmax(-1)
                x=torch.cat([x,y[:,None]],1)
        z=self.group(x)[:,:,s.e+1:]
        assert torch.equal(z[0],z[4])
        return {k:z[j].tolist()for j,k in enumerate(self.names)},self.error

@torch.inference_mode()
def main(key,bs):
    s=followup_model(key)
    exp=Use(s)
    cases=panel()
    out=dict(meta=s.meta(),site=exp.site,plans=exp.plans,cases=cases,bs=bs,ids={},diff=[])
    stage=Resume(key+'_routes_answer',out,['routes_answer','route_parts','left_plan','inside','routes_inside','inside_plan'])
    for i in range(0,len(cases),bs):
        ids,err=stage(i,lambda:exp.run(cases[i:i+bs]))
        for k,v in ids.items():out['ids'].setdefault(k,[]).extend(v)
        out['diff'].extend(err)
        print(key,i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(key+'_routes_answer',out)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
