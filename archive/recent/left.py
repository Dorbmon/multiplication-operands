"""Change one of the two multiplicand reads, preserving the recipient history."""
import sys,time
import torch
from short_sequence import followup_model
from runtime import archive
from batches import Resume
from interchange import hooks
from left_plan import SITES,four,panel,plan

class Left:
    def __init__(self,s):
        self.s=s
        self.plan=plan(s.key)
        self.names=['B','X','Y','J']+list(self.plan)
        self.moves={}
        for i in SITES[s.key]:
            self.moves[i]=[(self.names.index(k),s.r-3+t,j)
              for k,details in self.plan.items() if i in details
              for t,j in enumerate(details[i]) if j>=0]
    def group(self,x):return x.unflatten(0,(len(self.names),self.n))
    def at_values(self,h,i):
        x=self.group(h.clone())
        pos=self.s.r-3
        for j,k in [(0,2),(1,3)]:assert torch.equal(x[j,:,pos],x[k,:,pos])
        assert torch.equal(x[4:,:,pos:pos+2],x[:1,:,pos:pos+2].expand_as(x[4:,:,pos:pos+2]))
        for r,p,j in self.moves[i]:x[r,:,p]=x[j,:,p]
        return x.flatten(0,1)
    def at_output(self,x):
        y=self.group(x.clone())
        y[4:,:,:self.s.e]=y[:1,:,:self.s.e]
        return (y.flatten(0,1),)
    def generate(self,part):
        self.n=len(part)
        s=self.s
        prompts=[s.batch(a)for a in zip(*[four(*c)for c in part])]
        ids=prompts[0].repeat(len(self.names),1)
        self.group(ids)[:4]=torch.stack(prompts)
        x=self.group(ids)
        assert torch.equal(x[4:],x[:1].expand_as(x[4:]))
        with hooks() as add:
            for i in self.moves:
                att=s.layers[i].self_attn
                add(att.v_norm if hasattr(att,'v_norm') else att.v_proj,lambda m,a,h,i=i:self.at_values(h,i))
                add(att.o_proj,lambda m,a:self.at_output(a[0]),pre=True)
            for _ in range(4):
                y=s.m(ids,use_cache=False,logits_to_keep=1).logits[:,-1].argmax(-1)
                ids=torch.cat((ids,y[:,None]),1)
        y=self.group(ids)[:,:,s.e+1:]
        assert torch.equal(y[0],y[4])
        return {k:y[j].tolist()for j,k in enumerate(self.names)}
@torch.inference_mode()
def main(key,bs):
    s=followup_model(key)
    trial=Left(s)
    rows=panel()
    out=dict(meta=s.meta(),cases=rows,plan=trial.plan,bs=bs,sites=SITES[key],ids={})
    record=Resume(key+"_left",out,["left","left_plan","fixed_plan"])
    for j in range(0,len(rows),bs):
        ids=record(j,lambda:trial.generate(rows[j:j+bs]))
        for k,v in ids.items():out['ids'].setdefault(k,[]).extend(v)
        print(key,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(key+'_left',out)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
