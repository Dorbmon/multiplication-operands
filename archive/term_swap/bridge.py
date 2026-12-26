"""Use the same intervention interface for two different decoder architectures."""
import sys
import torch
import torch.nn.functional as F
from protocol import ROOT, facts,train_sites,terms

def model_for(key):
    if key=='q25':
        sys.path.insert(0,str(ROOT.parent/'decomposition'))
        from exchange import Frozen,metadata
        s=Frozen()
        s.meta=metadata()
        return s
    assert key=='q35s'
    return EarlierState()

class Prefix:
    """Read prior state at specific rows. Never write to the shared bank."""
    def __init__(self,memory,ix):
        self.memory=memory
        self.ix=ix
    def take(self,i,j):
        return self.memory[i][j].index_select(0,self.ix)
    def get_recurrent_state(self,i,state_idx=0):return self.take(i,0)
    def get_conv_state(self,i,state_idx=0):return self.take(i,1)
    def is_recording_past(self,i):return False
    def increase_count(self,*args):pass
    def update_recurrent_state(self,*args,**kwargs):pass
    def update(self,k,v,i,**kwargs):
        return torch.cat([self.take(i,0),k],2),torch.cat([self.take(i,1),v],2)

class EarlierState:
    """Cache just the text before the tens query, including the later recurrent states."""
    @torch.no_grad()
    def __init__(self,bs=16):
        sys.path.insert(0,str(ROOT.parent/'recent'))
        from runtime import Model
        from interchange import hooks
        self.s=s=Model('q35s')
        self.meta=s.meta()
        self.sites=train_sites('q35s')
        assert s.digits==list(range(15,25)) and s.nl==[198] and len(s.layers)==24
        self.rows=facts()
        self.pos={}
        raw={i:[]for i in self.sites}
        caches={i:[[],[]]for i in self.sites[:-1]}
        generated=[]
        check=[]
        for j in range(0,len(self.rows),bs):
            part=self.rows[j:j+bs]
            x=s.batch(part)
            first=s.m(x,use_cache=True,logits_to_keep=1)
            cache=first.past_key_values
            hundreds=s.targets([n*b for n,b in part])[:,:1]
            y=first.logits[:,-1].argmax(1,keepdim=True)
            seq=[y]
            for i in self.sites[:-1]:
                l=s.layers[i]
                if hasattr(l,'linear_attn'):
                    a,b=cache.get_recurrent_state(i),cache.get_conv_state(i)
                else:
                    a,b=cache.layers[i].keys,cache.layers[i].values
                for dst,t in zip(caches[i],(a,b)):dst.append(t.contiguous().clone())
            def keep(i,v,kw):
                if kw.get('position_embeddings') is not None and i not in self.pos:
                    self.pos[i]=tuple(t[:1].contiguous().clone()for t in kw['position_embeddings'])
                raw[i].append(v[:,0].float().clone())
            # If the first token was wrong, keep the greedy trajectory
            # separate from the original-prefix single-query analysis.
            actual=torch.equal(y,hundreds)
            if not actual:
                forced=s.m(x,use_cache=True,logits_to_keep=1).past_key_values
            with hooks()as add:
                for i in self.sites[:-1]:
                    add(s.layers[i],lambda m,a,kw,i=i:keep(i,a[0],kw),pre=True,kw=True)
                add(s.layers[-1],lambda m,a,h:keep(24,h,{}))
                out=s.m(hundreds,past_key_values=cache if actual else forced,use_cache=True,logits_to_keep=1)
                test=out.logits[:,-1].argmax(1,keepdim=True)
                check.append(torch.cat([hundreds,test],1))
            if not actual:
                del forced
                out=s.m(y,past_key_values=cache,use_cache=True,logits_to_keep=1)
            for step in range(1,4):
                y=out.logits[:,-1].argmax(1,keepdim=True)
                seq.append(y)
                if step<3:out=s.m(y,past_key_values=cache,use_cache=True,logits_to_keep=1)
            generated.append(torch.cat(seq,1))
            del cache,out,first
            if j%(bs*10)==0:print('prefix',j,torch.cuda.max_memory_allocated()/2**30,flush=True)
        self.prefix=torch.cat(check)
        self.clean=torch.cat(generated)
        self.ok=(self.clean==s.targets([n*b for n,b in self.rows])).all(1)
        assert torch.equal(self.clean[self.ok,:2],self.prefix[self.ok])
        self.bank={i:torch.cat(v)for i,v in raw.items()}
        self.cache={}
        for i in self.sites[:-1]:
            self.cache[i]=tuple(torch.cat(z)for z in caches.pop(i))
        for i in self.sites:
            idx=torch.arange(len(self.rows),device='cuda')
            z=torch.cat([self.logits(self.bank[i][q],q,i,True)for q in idx.split(bs)])
            if not torch.equal(z,self.prefix[:,1]):
                print('validation',i,int((z!=self.prefix[:,1]).sum()),flush=True)
                raise ValueError('frozen prefix changed a native argmax')
        print('verified',int(self.ok.sum()),len(self.rows),flush=True)
    def logits(self,residual,idx,site,full=False):
        x=residual.bfloat16().unsqueeze(1)
        p=Prefix(self.cache,idx)
        for i in range(site,24):
            x=self.s.layers[i](x,position_embeddings=self.pos.get(i),cache=p)
        z=self.s.m.model.norm(x[:,0])
        if full:return self.s.m.lm_head(z).argmax(-1)
        return F.linear(z,self.s.m.lm_head.weight[15:25]).float()
