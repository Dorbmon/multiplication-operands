"""Test the first MLP as a role-independent input to the entire model."""
import sys,time
from pathlib import Path
import torch
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'circuit'))
from engine import Model,hooks,archive,metadata,plus
from input_plan import TASKS,panel,channel_sets

def codes(s):
    l=s.layers[0]
    m=l.mlp
    e=s.m.model.embed_tokens(torch.arange(15,25,device='cuda'))
    x=l.post_attention_layernorm(e)
    v=m.act_fn(m.gate_proj(x))*m.up_proj(x)
    w=m.down_proj(v)
    assert torch.equal(w,m(x))
    # Square-error order and selection use higher precision on CPU.
    a=v.cpu().double().numpy()
    mat=m.down_proj.weight.cpu().double().numpy().T
    a-=a.mean(0)
    score=np.sum(a**2,axis=0)*np.sum(mat**2,axis=1)
    order=np.argsort(-score,kind='stable')
    # Accumulate omitted terms in reverse, without storing all residuals.
    tail=np.zeros((10,mat.shape[1]))
    errors=[0.]
    for i in order[::-1]:
        tail+=a[:,i,None]*mat[i]
        errors.append(float(np.sum(tail*tail)))
    errors=np.array(errors[::-1])
    errors/=errors[0]
    count=int(np.flatnonzero(errors<.1)[0])
    sets=channel_sets(len(order),count,order)
    header=dict(errors=errors.tolist(),count=count,order=order.tolist(),score=score.tolist(),
                width=len(order),mlp=w.float().tolist(),channels=v.float().tolist())
    return header,e,v,w,sets

class Constant:
    def __init__(self,s,key,code):
        self.s=s
        self.design=d=panel(key)
        self.steps=d['steps']
        self.e,self.codes,self.writes=code[1:4]
        self.sets=code[4] if key=='mul' else {}
        self.names=['null','sham','direct','delta','context','wrong']+list(self.sets)
        self.idx={k:j for j,k in enumerate(self.names)}
        start=len(s.t.encode(d['prefix'],add_special_tokens=False))
        self.pos=list(range(start,start+d['w']))+list(range(start+d['w']+1,start+d['w']+1+d['h']))
        self.p=torch.tensor(self.pos,device='cuda')
        self.l=s.layers[0]
        if self.sets:
            z=torch.zeros(len(self.sets),self.codes.size(1),device='cuda',dtype=torch.bool)
            for j,indices in enumerate(self.sets.values()):z[j,indices]=True
            self.mask=z[:,None,None,:]
    def tokens(self,rows):
        d=self.design
        def text(n,b):return d['prefix']+str(n)+d['op']+str(b)+'='
        ids=torch.tensor([self.s.t.encode(text(*q),add_special_tokens=False)for q in rows],device='cuda')
        assert ids.size(1)==self.pos[-1]+2
        assert torch.equal(self.digits(rows),ids.index_select(1,self.p)-15)
        return ids
    def digits(self,rows):
        return torch.tensor([[int(x)for x in str(n)+str(b)]for n,b in rows],device='cuda')
    def group(self,z):return z.unflatten(0,(len(self.names),self.n))
    def output(self,m,a,h):
        z=self.group(h.clone())
        k=self.idx
        w=self.writes[self.new]
        ref=z[0].index_select(1,self.p)
        z[k['sham'],:,self.p]=ref
        z[k['direct'],:,self.p]=w
        z[k['wrong'],:,self.p]=self.writes[(self.new+3)%10]
        z[k['delta'],:,self.p]=plus(ref,w.float()-self.writes[self.base].float())
        z[k['context'],:,self.p]=self.ctx
        return z.flatten(0,1)
    def cut(self,m,args):
        z=self.group(args[0].clone())
        old=z[0].index_select(1,self.p)
        assert torch.equal(z[6:].index_select(2,self.p),old[None].expand((len(self.sets),)+old.shape))
        z[6:,:,self.p]=torch.where(self.mask,self.codes[self.new][None],old[None])
        return (z.flatten(0,1),)
    def attention(self,m,a,h):
        att=self.group(h)[0].index_select(1,self.p)
        assert torch.equal(att,att[:1].expand_as(att))
        # Evaluate outside the hooked MLP, with the same frozen weights.
        u=self.l.post_attention_layernorm(self.e[self.new]+att)
        q=self.l.mlp
        t=q.act_fn(q.gate_proj(u))*q.up_proj(u)
        self.ctx=torch.nn.functional.linear(t,q.down_proj.weight)
    def generate(self,anchor,rows):
        self.n=len(rows)
        self.new=self.digits(rows)
        self.base=self.digits([anchor])
        ids=self.tokens([anchor]).repeat(len(self.names)*self.n,1)
        assert torch.equal(ids,ids[:1].expand_as(ids))
        with hooks()as add:
            add(self.l.self_attn.o_proj,self.attention)
            if self.sets:add(self.l.mlp.down_proj,self.cut,pre=True)
            add(self.l.mlp,self.output)
            start=self.s.m(ids,use_cache=True,logits_to_keep=1)
        out=self.group(self.decode(None,start))
        assert torch.equal(out[0],out[1]) and torch.equal(out[0],out[0,:1].expand_as(out[0]))
        return {key:out[j].tolist()for j,key in enumerate(self.names)}
    def decode(self,x,a=None):
        # One prompt pass, no replay of a cached read older than the patch.
        m=self.s.m
        if a is None:a=m(x,use_cache=True,logits_to_keep=1)
        digits=[a.logits[:,-1].argmax(-1)]
        for i in range(1,self.steps):
            a=m(digits[-1][:,None],use_cache=True,logits_to_keep=1,past_key_values=a.past_key_values)
            digits.append(a.logits[:,-1].argmax(-1))
        return torch.stack(digits,1)

@torch.inference_mode()
def main(keys):
    s=Model()
    table=codes(s)
    print('selected',table[0]['count'],'of',table[0]['width'])
    for k in keys:
        trial=Constant(s,k,table)
        d=trial.design
        bs=12 if k=='mul'else 40
        rows=d['rows']
        result=dict(meta=metadata(),design=d,task=k,bs=bs,ids={},sets=trial.sets)
        if k=='mul':result['book']=table[0]
        for tag,anchor in zip(['small','large'],d['anchors']):
            for j,c in enumerate(range(0,len(rows),bs)):
                part=rows[c:c+bs]
                q=trial.generate(anchor,part+[part[0]]*(bs-len(part)))
                for label,y in q.items():result['ids'].setdefault(tag+'_'+label,[]).extend(y[:len(part)])
                if j%5==0:print(k,tag,c,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        for j in range(0,len(rows),bs):
            p=rows[j:j+bs]
            clean=trial.decode(trial.tokens(p+[p[0]]*(bs-len(p))))[:len(p)]
            result['ids'].setdefault('native',[]).extend(clean.tolist())
        archive(ROOT/'data'/('input_'+k+'.json.gz'),result)
if __name__=='__main__':main(sys.argv[1:]or TASKS)
