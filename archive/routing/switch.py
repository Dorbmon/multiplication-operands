"""Switch O internally without exposing the free trajectory to an answer."""
import sys,time
import torch
from plan import PREFIX,grid,directed
from query import Model,hooks,archive,metadata,tokens,ROOT
from switch_plan import trials,ALL

class Branches:
    # Axis 0 is an independent experiment. Within each, axis 1 holds
    # original, alternative and edited trajectories with identical histories.
    def __init__(self,s,width):
        self.s=s
        self.width=width
    def group(self,x):return x.unflatten(0,(self.width,3,self.n))
    def repeat(self,x):return x.repeat(3*self.width,1)
    def arm(self,spec):
        self.plans={}
        self.reset={}
        for j,rule in enumerate(spec):
            switch=rule.get('switch')
            if switch:self.set((0,switch),j,0,1)
            for k,p in [('operator',0),('right',1),('equals',2),('keep_right',1),('keep_equals',2)]:
                source=int(not k.startswith('keep'))
                levels=rule.get(k,())
                if k=='operator' and rule.get('fix'):
                    for i in range(24):self.set((i,'res'),j,p,int(i in levels))
                else:
                    for i in levels:self.set((i,'res'),j,p,source)
            if 'site'not in rule:continue
            i=rule['site']
            hs=rule['heads']
            tag=rule['kind']
            other=[h for h in ALL if h not in hs]
            if tag=='heads':
                self.set((i,'o'),j,rule['pos'],hs,0 if switch else 1,rule.get('first',False),rule.get('later',False))
            else:
                assert not switch and rule['pos']=='E'
                for t in tag:self.set((i,t),j)
                self.set((i,'o'),j,'E',other,0,False,False)
                self.set((i,'o'),j,'R',ALL,0,True,False)
    def set(self,key,*args):self.plans.setdefault(key,[]).append(args)
    def patch(self,x,actions):
        if not self.prompt:return x
        y=self.group(x.clone())
        for j,p,src in actions:y[j,2,:,p]=y[j,src,:,p]
        return y.flatten(0,2)
    def inner(self,h,what,actions):
        if not self.prompt and what!='q':return h
        z=self.group(h.clone())
        pos=slice(2 if self.prompt else 0,None)if what=='q'else 1
        for j, in actions:z[j,2,:,pos]=z[j,1,:,pos]
        return z.flatten(0,2)
    def output(self,x,actions):
        y=self.group(x.clone()).unflatten(-1,(14,64))
        for j,pos,heads,src,first,later in actions:
            if (later and self.prompt)or ((pos=='R'or first)and not self.prompt):continue
            a=1 if pos=='R'else slice(2 if self.prompt else 0,None)
            y[j,2,:,a,list(heads)]=y[j,src,:,a,list(heads)]
        return (y.flatten(-2).flatten(0,2),)
    def attach(self,add):
        for (i,what),actions in self.plans.items():
            m=self.s.layers[i]
            if what=='res':
                add(m,lambda m,a,w=actions:(self.patch(a[0],w),*a[1:]),pre=True)
            elif what in ('a','m'):
                mod=m.self_attn.o_proj if what=='a' else m.mlp
                add(mod,lambda m,a,h,w=actions:self.patch(h,w))
            elif what=='o':
                add(m.self_attn.o_proj,lambda m,a,w=actions:self.output(a[0],w),pre=True)
            else:
                assert what in ('k','v','q')
                add(getattr(m.self_attn,what+'_proj'),lambda m,a,h,w=actions,k=what:self.inner(h,k,w))
    def run(self,t,part):
        self.arm(part)
        tokens=t.clone()
        cache=self.cache
        cache.crop(self.start)
        seq=[]
        with hooks()as add:
            self.attach(add)
            for i in range(4):
                self.prompt=i==0
                o=self.s.m(tokens,past_key_values=cache,use_cache=True,logits_to_keep=1)
                assert o.past_key_values is cache
                y=self.group(o.logits[:,-1].argmax(1))
                if i==0:
                    assert torch.equal(y[:,0],y[:1,0].expand_as(y[:,0]))
                    assert torch.equal(y[:,1],y[:1,1].expand_as(y[:,1]))
                seq.append(y.clone())
                tokens=y[:,2:3].expand_as(y).contiguous().view(-1,1)
        result=torch.stack(seq,-1)
        for k,p in enumerate(part):
            if not p:assert torch.equal(result[k,0],result[k,2])
            if p==dict(operator=(0,)):assert torch.equal(result[k,1],result[k,2])
        return result[:len(part),2]
    def group_cases(self,rows,spec):
        table=tokens(self.s,rows)
        self.n=len(rows)
        self.start=table.size(-1)-3
        init=self.repeat(table[0,:,:-3])
        self.cache=self.s.m.model(init,use_cache=True).past_key_values
        items=list(spec.values())
        result=[]
        for a,b in directed():
            t=self.repeat(table[a,:,-3:])
            self.group(t)[:,1]=table[b,:,-3:]
            trials=[]
            for j in range(0,len(items),self.width):
                trials.append(self.run(t,items[j:j+self.width]))
            result.append(torch.cat(trials))
        del self.cache
        return torch.stack(result,0).permute(2,0,1,3).tolist()

@torch.inference_mode()
def main(bs,width,pilot=False):
    s=Model(PREFIX)
    engine=Branches(s,width)
    spec=trials()
    rows=grid('test')
    print('tests',len(spec),flush=True)
    o=dict(meta=metadata(),bs=bs,width=width,prefix=PREFIX,plan=spec,directions=directed(),cases=rows,ids=[])
    for j in range(0,len(rows),bs):
        o['ids'].extend(engine.group_cases(rows[j:j+bs],spec))
        print(j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        if pilot:return
    archive(ROOT/'data'/'switch.json.gz',o)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]),'pilot' in sys.argv)
