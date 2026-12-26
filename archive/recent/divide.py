"""Intervene on R for each softmax head and query separately."""
import sys
import time
import torch
from batches import Resume
from short_sequence import followup_model
from runtime import archive
from interchange import hooks
from divide_plan import SITES,cases,plans,predictions,choose,scores,load

class Split:
    def __init__(self,s,design):
        self.s=s
        self.sites=SITES[s.key]
        self.design=design
        self.arms=list(design)
        self.count=len(design)
        self.names=['clean','target']+self.arms
        self.active=slice(2,2+self.count)
        self.mate=slice(2+self.count,None)
        self.masks={}
        for i in sorted(set(self.sites)):
            att=s.layers[i].self_attn
            H=att.o_proj.in_features//att.head_dim
            mask=torch.zeros(self.count,1,4,H,1,dtype=torch.bool,device='cuda')
            for j,bits in enumerate(design.values()):
                for g,site in enumerate(self.sites):
                    if site!=i:continue
                    col=(7,8)[g] if s.key=='q25' else slice(None)
                    for pos in range(3):mask[j,:,pos,col,:]=bool((bits[g]>>pos)&1)
            self.masks[i]=mask
    def group(self,x):
        return x.unflatten(0,(2+2*self.count,self.n))
    def value(self,h):
        z=self.group(h.clone())
        z[self.mate,:,self.s.r]=z[1,:,self.s.r]
        return z.flatten(0,1)
    def output(self,i,att,args):
        z=self.group(args[0].clone()).unflatten(-1,(-1,att.head_dim))
        y=z[self.active,:,self.s.e:]
        ref=z[self.mate,:,self.s.e:]
        z[self.active,:,self.s.e:]=torch.where(self.masks[i][:,:,:y.size(2)],ref,y)
        return (z.flatten(-2).flatten(0,1),)
    def branch(self,h):
        z=self.group(h.clone())
        z[self.mate]=z[self.active]
        return z.flatten(0,1)
    def run(self,rows,free):
        s=self.s
        self.n=len(rows)
        facts=[(n,b)for n,b,d in rows]
        target=[(n,d)for n,b,d in rows]
        truth=predictions(rows)
        def prompt(label):
            return s.batch(target if label=='target' else facts,None if free else truth[label])
        tpl={k:prompt(k) for k in ['clean','target','high','low']}
        arr=[tpl['clean'],tpl['target']]
        arr+=[tpl['clean'],s.batch(facts,None if free else truth['target'])]
        for _ in range((self.count-2)//2):arr+=[tpl['high'],tpl['low']]
        x=torch.cat(arr+arr[2:])
        q=self.group(x)
        assert torch.equal(q[2:,:,:s.e+1],q[:1,:,:s.e+1].expand_as(q[2:,:,:s.e+1]))
        with hooks() as add:
            for i in self.masks:
                a=s.layers[i].self_attn
                add(a.v_norm if hasattr(a,'v_norm') else a.v_proj,lambda m,a,h:self.value(h))
                add(a.o_proj,lambda m,args,i=i,a=a:self.output(i,a,args),pre=True)
                if i!=max(self.sites):add(s.layers[i],lambda m,a,h:self.branch(h))
            if free:
                for _ in range(4):
                    y=self.group(s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1].argmax(-1))
                    y[self.mate]=y[self.active]
                    x=torch.cat([x,y.flatten()[:,None]],1)
                result=self.group(x)[:,:,s.e+1:]
            else:
                h=s.m.model(x,use_cache=False).last_hidden_state[:,-4:]
                ids=torch.cat([s.m.lm_head(t).argmax(-1)for t in h.split(48)])
                result=self.group(ids)
        assert torch.equal(result[0],result[2])
        return {k:result[j].tolist()for j,k in enumerate(self.names)}

@torch.inference_mode()
def main(key,bs,stages):
    s=followup_model(key)
    for phase in stages:
        dev=phase=='dev'
        selected=None if dev else choose(load(key+'_divide_dev'))
        masks=list(range(16))if dev else sorted({selected,0,3,12,15})
        tracker=Split(s,plans(masks))
        rows=cases(phase)
        out=dict(stage=phase,meta=s.meta(),sites=SITES[key],masks=masks,selected=selected,plans=tracker.design,bs=bs,cases=rows,ids={})
        stage=Resume(key+'_divide_'+phase,out,['divide','divide_plan'])
        for j in range(0,len(rows),bs):
            for k,y in stage(j,lambda:tracker.run(rows[j:j+bs],not dev)).items():out['ids'].setdefault(k,[]).extend(y)
            print(key,phase,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        track=scores(out)
        i=choose(out) if dev else selected
        print('selected',i,'eligible',track['eligible'],track['masks'][str(i)])
        archive(key+'_divide_'+phase,out)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3:])
