"""Feed actual values in both multiplication orders. Each recipient is free to decode."""
import sys,time
import torch
from panel_shift import ROOT,DATA,PREFIX,cases
from mirror_plan import plans,sample
sys.path.insert(0,str(ROOT.parent/'circuit'))
from engine import Model,metadata,archive,hooks

class Match:
    def __init__(self,s,reverse):
        self.s=s
        self.reverse=reverse
        self.spec=plans(reverse)
        self.modes=['base','target','same','cross']
        self.positions=[0,0,3,3] if reverse else [3,3,0,0]
        self.index=self.positions[0]
        self.labels=list(self.spec)
        self.groups=len(self.labels)*2
        self.control=0
    def token(self,n,b,reverse):
        text=f'{b}*{n}=' if reverse else f'{n}*{b}='
        x=self.s.t.encode(PREFIX+text,add_special_tokens=False)
        assert x[:self.p]==self.s.template and len(x)==self.p+5
        assert x[self.p+(0 if reverse else 3)]==15+b
        return x
    def source(self,rows):
        self.n=len(rows)
        self.p=len(self.s.template)
        x=torch.tensor([[self.token(n,k,order)for order in [self.reverse,not self.reverse]
             for k in [b,d]] for n,b,d in rows],device='cuda').transpose(0,1)
        def take(v):
            z=v.unflatten(0,(4,self.n))
            return {k:z[i,:,self.p+position].clone() for i,(k,position)in enumerate(zip(self.modes,self.positions))}
        def early(m,a,h):self.early=take(h)
        def late(m,a,h):self.late=take(h)
        with hooks()as add:
            add(self.s.layers[0].mlp,early)
            add(self.s.layers[16].self_attn.v_proj,late)
            ref=self.s.m(x.flatten(0,1),use_cache=False,logits_to_keep=1).logits[:,-1].argmax(-1)
        self.form=ref.view(4,self.n)
        return x
    def group(self,z):
        return z.unflatten(0,(len(self.labels),2,self.n))
    def first(self,m,a,h):
        if self.t:return
        z=self.group(h.clone())
        for j,(option,_,_,_)in enumerate(self.spec.values()):
            if option!='none':z[j,:,:,self.index]=self.early[option]
        return z.flatten(0,2)
    def value(self,m,a,h):
        if self.t:return
        z=self.group(h.clone())
        for j,(flag,opt,_,_)in enumerate(self.spec.values()):
            if opt=='none':continue
            if flag=='none':assert torch.equal(z[j,1,:,self.index],z[0,0,:,self.index])
            if opt=='base':
                z[j,0,:,self.index]=z[0,0,:,self.index]
            else:z[j,0,:,self.index]=self.late[opt]
        return z.flatten(0,2)
    def head(self,m,args):
        y=self.group(args[0].clone())
        g=y.unflatten(-1,(14,64))
        for j,(_,option,early,late)in enumerate(self.spec.values()):
            if option=='none':continue
            # The mate has the same M0 edit, no value change, and has
            # received every previous token picked by its recipient.
            x=g[j]
            if not self.t:
                x[0,:,:self.index+1]=x[1,:,:self.index+1]
                off=[h for h in range(14)if h not in early]
                if off and self.index<3:x[0,:,self.index+1:4,off]=x[1,:,self.index+1:4,off]
            off=[h for h in range(14)if h not in late]
            if off:x[0,:,-1,off]=x[1,:,-1,off]
        return (y.flatten(0,2),)
    def run(self,rows):
        prompts=self.source(rows)
        N=self.groups*self.n
        p=prompts[0,:,:self.p].repeat(self.groups,1)
        past=self.s.m.model(p,use_cache=True).past_key_values
        x=prompts[0,:,self.p:].repeat(self.groups,1)
        y=[]
        with hooks()as add:
            l=self.s.layers[16].self_attn
            add(l.v_proj,self.value)
            add(l.o_proj,self.head,pre=True)
            add(self.s.layers[0].mlp,self.first)
            for t in range(4):
                self.t=t
                ids=self.s.m(x,past_key_values=past,use_cache=True,logits_to_keep=1).logits[:,-1].argmax(-1)
                choice=self.group(ids)[:,0]
                y.append(choice)
                x=choice[:,None].expand(-1,2,-1).reshape(N,1)
        del past
        tokens=torch.stack(y,-1)
        assert torch.equal(tokens[0],tokens[1])
        # Independent donor control, using the same cached prompt and
        # intervention batch layout, with no hooks at any layer.
        whole=prompts[1,:,:self.p].repeat(self.groups,1)
        cache=self.s.m.model(whole,use_cache=True).past_key_values
        x=prompts[1,:,self.p:].repeat(self.groups,1)
        z=[]
        for _ in range(4):
            x=self.s.m(x,past_key_values=cache,use_cache=True,logits_to_keep=1).logits[:,-1].argmax(-1,keepdim=True)
            z.append(x[:self.n])
        return {**{k:tokens[i].tolist()for i,k in enumerate(self.labels)},'target':torch.cat(z,-1).tolist()}

@torch.inference_mode()
def main(bs):
    s=Model(PREFIX)
    rows=sample('test')
    assert not {(n,min(b,d),max(b,d))for n,b,d in rows}&{(n,min(b,d),max(b,d))for n,b,d in cases()}
    out=dict(meta=metadata(),prefix=PREFIX,bs=bs,rows=rows,orders={})
    for reverse in [False,True]:
        worker=Match(s,reverse)
        v=out['orders']['reverse'if reverse else 'direct']=dict(plans=worker.spec,ids={})
        for j in range(0,len(rows),bs):
            part=rows[j:j+bs]
            result=worker.run(part+[part[0]]*(bs-len(part)))
            for k,y in result.items():v['ids'].setdefault(k,[]).extend(y[:len(part)])
            print(reverse,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(DATA/'mirror.json.gz',out)
if __name__=='__main__':main(int(sys.argv[1]))
