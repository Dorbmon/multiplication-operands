"""Expose donor information to answer queries, returning the prompt to baseline."""
import sys,time
import torch
from short_sequence import followup_model
from runtime import archive
from interchange import perform,Sweep
from panel import continuations
from scoring import load,Scores
from cache_plan import scan,heads,test,Outcomes,choose

class Answers(Sweep):
    scored_query=1
    def modify_v(self,v):
        if self.current is None:
            self.saved['ev']=self.regroup(v)[:,:,self.e].clone()
        out=super().modify_v(v)
        if self.current is not None and self.ops['ev']:
            out=out.clone()
            for j,e in self.ops['ev']:self.regroup(out)[j,:,self.e]=self.saved['ev'][e.src]
        return out

    def out_hook(self,m,args):
        if self.current is None:return super().out_hook(m,args)
        self.ops['v'].extend(self.ops['ev'])
        return super().out_hook(m,args)

    def layer_end(self,i,m,args,kw,h):
        super().layer_end(i,m,args,kw,h)
        # At every layer the whole prompt exits in the recipient state.
        # Different histories can persist only at the answer-token positions.
        base=self.regroup(h)[0]
        for name in self.by_layer[i]:self.state[name][:,:self.e+1]=base[:,:self.e+1]

@torch.inference_mode()
def main(key,bs,stages):
    s=followup_model(key)
    site=Scores(load(key+'_dev')).select()['edge']
    for stage in stages:
        cases=continuations('test' if stage=='test' else 'dev')
        if stage=='dev':plan=scan(len(s.layers),site)
        else:
            dev=Outcomes(load(key+'_cache_dev'))
            if stage=='heads':plan=heads(dev)
            else:
                assert stage=='test'
                hs=Outcomes(load(key+'_cache_heads'))
                plan=test(dev,hs,site)
        print(key,stage,len(plan),time.ctime(),flush=True)
        obj=perform(s,cases,plan,bs=bs,engine=Answers)
        obj.update(bs=bs,read=site)
        q=Outcomes(obj)
        for k,v in q.ids.items():
            if k=='identity' or k.startswith('sham'):
                assert obj['ids'][k]==obj['ids']['reference']
            if k!='target':assert (v[:,0]==q.ids['clean'][:,0]).all()
        archive(key+'_cache_'+stage,obj)
        print(q.select() if stage=='dev' else q.summary()['count'],flush=True)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3:])
