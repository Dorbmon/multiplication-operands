"""Supply a hundreds digit, then follow changes at the tens decision."""
import gzip,json,time
import numpy as np
import torch
from short import Model,Batch,metadata,archive,chunks,DATA,NEW,FRESH
from receiver_plan import rows,READ

class Decision:
    def __init__(self,s,part,channel):
        self.s=s
        self.channel=channel
        self.b=b=Batch(s,part)
        self.n=len(part)
        self.clean=b.run(steps=4)
        self.truth=torch.as_tensor([n*d//100+15 for n,d in part],device='cuda')
        self.free=self.clean[:,0]
        self.end=b.r+2
        self.output={}

    def run(self,name,digit,source=None,mode='natural'):
        b=self.b
        b.past.crop(self.end)
        states={}
        def intervene(q,add):
            if q.i!=1:return
            def take(m,args):
                x=args[0]
                heads=x.view(self.n,14,64)
                states['attention']=heads.clone()
                if mode in ('read','all'):
                    y=heads.clone()
                    pos=list(READ)if mode=='read'else list(range(14))
                    y[:,pos]=source['attention'][:,pos]
                    return (y.view_as(x),)
            def scalar(m,args):
                x=args[0]
                states['value']=x[:,0,self.channel].clone()
                if mode=='cell':
                    y=x.clone()
                    y[:,0,self.channel]=source['value']
                    return (y,)
            add(q.layers[22].self_attn.o_proj,take,pre=True)
            add(q.layers[22].mlp.down_proj,scalar,pre=True)
        ids=[digit]
        for b.i in range(1,4):
            f=b.step(ids[-1][:,None],intervene)
            if b.i==1:logits=f[:,15:25].float().tolist()
            ids.append(f.argmax(-1))
        full=torch.stack(ids,1)
        self.output[name]=dict(ids=full.tolist(),logits=logits,z=states['value'].float().tolist())
        return states

    def evaluate(self):
        p=self.truth
        base=self.run('base',self.free)
        assert self.output['base']['ids']==self.clean.tolist()
        goal=self.run('correct',p)
        self.run('correct_old',p,base,'cell')
        self.run('free_true',self.free,goal,'cell')
        for i in range(1,9):
            self.run('digit'+str(i),torch.full_like(p,15+i))
        for k in ('all','cell','read'):
            self.run('self_'+k,p,goal,k)
            assert self.output['self_'+k]==self.output['correct']
        for label,d in [('lower',(p-1).clamp_min(16)),('higher',(p+1).clamp_max(23))]:
            donor=self.run(label,d)
            for k in ('all','cell','read'):
                self.run('give_'+label+'_'+k,p,donor,k)
                self.run('restore_'+label+'_'+k,d,goal,k)
        return self.output

@torch.inference_mode()
def main():
    earlier=json.load(gzip.open(DATA/'short.json.gz'))
    channel=earlier['first']
    assert channel==3533
    bs=earlier['bs']
    ps=rows('native')
    result=dict(meta=metadata(),bs=bs,rows=ps,channel=channel,panels={})
    for label,prompt in [('original',None),('new',NEW),('fresh',FRESH)]:
        s=Model(prompt)if prompt else Model()
        ref=earlier['results'][label+'_native']
        assert s.prefix==ref['prefix']
        results=[]
        for i,part in enumerate(chunks(ps,bs)):
            v=Decision(s,part,channel).evaluate()
            old=ref['groups'][i]
            assert v['base']==dict(ids=old['ids']['base'],logits=old['logits']['base'],z=old['z'])
            results.append(v)
            print(label,i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        result['panels'][label]=dict(prefix=s.prefix,groups=results)
        del s
    archive(DATA/'history.json.gz',result)
if __name__=='__main__':main()
