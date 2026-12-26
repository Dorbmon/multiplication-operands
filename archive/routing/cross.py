"""Change the operator and right digit with separate, synchronized donors."""
import time,sys
import torch
from query import ROOT,Model,archive,metadata,hooks,Done
from cross_plan import designs
from cross_plan import cases
from plan import PREFIX,OPS

class Intervention:
    def __init__(self,s,width):
        self.s=s
        self.width=width
        self.start=len(s.template)
        self.codes=[s.t.encode(k,add_special_tokens=False)for k in OPS]
        assert all(len(a)==1 for a in self.codes)
    def token(self,n,op,b):
        x=[15+n//10,15+n%10]+self.codes[op]+[15+b,28]
        prompt=PREFIX+str(n)+OPS[op]+str(b)+'='
        assert self.s.template+x==self.s.t.encode(prompt,add_special_tokens=False)
        return x
    def inputs(self,rows):
        # For each operator source keep its own original comparison.
        x=[]
        for n,b,d,a,c,m,f in rows:
            x.append([self.token(n,a,b),self.token(n,c,b),self.token(m,a,f),self.token(m,c,f),
                      self.token(n,a,d),self.token(m,0,d)])
        return torch.tensor(x,device='cuda').transpose(0,1).contiguous()
    def full(self,z):
        x=torch.tensor(self.s.template,device='cuda')[None].expand(len(z),-1)
        return torch.cat([x,z],1)
    def sources(self,rows):
        # Deliberately stop at R, with no '=' and no answer tokens.
        x=self.full(rows[4:,:,:4].flatten(0,1))
        def keep(y):return y[:,-1].unflatten(0,(2,self.n)).clone()
        def m0(m,a,h):self.early=keep(h)
        def values(m,a,h):
            self.late=keep(h)
            raise Done
        with hooks()as add:
            add(self.s.layers[0].mlp,m0)
            add(self.s.layers[16].self_attn.v_proj,values)
            try:self.s.m.model(x,use_cache=False)
            except Done:pass
    def group(self,y):return y.unflatten(0,(self.width,4,self.n))
    def initial(self,m,a,h):
        if not self.first:return h
        z=self.group(h.clone())
        for i,(src,o,r)in enumerate(self.sub):
            if o=='M':z[i,2:,:,2]=z[i,1,:,2]
            if r=='M':z[i,2:,:,3]=self.early[int(src=='foreign')]
        return z.flatten(0,2)
    def operation(self,m,a):
        y=self.group(a[0].clone())
        z=y.unflatten(-1,(14,64))
        read=slice(4 if self.first else 0,None)
        for i,(src,op,r)in enumerate(self.sub):
            if op in ('none','M'):continue
            heads={'seven':[7],'thirteen':[13]}.get(op,[7,13])
            for h in heads:
                t=z[i,:,:,read,h]
                if op=='delta':t[2:]=(t[2:].float()+(t[1].float()-t[0].float())).to(t.dtype)
                elif op=='sham':t[2]=t[3]
                elif op=='hold':t[2:]=t[0]
                else:t[2:]=t[1]
        return (y.flatten(0,2),)
    def values(self,m,a,h):
        if not self.first:return h
        z=self.group(h.clone())
        for i,src,other in self.paired:z[i,2,:,3]=self.late[src]
        return z.flatten(0,2)
    def restore(self,m,a):
        y=self.group(a[0].clone())
        z=y.unflatten(-1,(14,64))
        for i,src,other in self.paired:
            if self.first:z[i,2,:,:4]=z[i,3,:,:4]
            z[i,2,:,:,other]=z[i,3,:,:,other]
        return (y.flatten(0,2),)
    def decode(self,z,sub):
        self.sub=sub
        self.paired=[]
        cache=self.cache
        cache.crop(self.start)
        x=z[0].repeat(self.width*4,1)
        q=self.group(x)
        for i,(src,o,r)in enumerate(sub):
            q[i,:2]=z[:2] if src=='match' else z[2:4]
            if r in ('M','none'):continue
            active={'seven':[7],'eight':[8],'pair':[7,8]}[r]
            self.paired.append((i,int(src=='foreign'),[j for j in range(14)if j not in active]))
        seq=[]
        with hooks()as add:
            add(self.s.layers[0].mlp,self.initial)
            add(self.s.layers[14].self_attn.o_proj,self.operation,pre=True)
            layer=self.s.layers[16].self_attn
            add(layer.v_proj,self.values)
            add(layer.o_proj,self.restore,pre=True)
            for j in range(4):
                self.first=j==0
                result=self.s.m(x,past_key_values=cache,use_cache=True,logits_to_keep=1)
                token=self.group(result.logits[:,-1].argmax(-1))[:,2]
                seq.append(token)
                x=token[:,None].expand(self.width,4,self.n).contiguous().view(-1,1)
        return torch.stack(seq,-1)[:len(sub)]

    def validation(self,rows):
        # New forward pass without hooks, after all interventions have run.
        kinds=[]
        for n,b,d,a,c,m,f in rows:
            kinds.extend([self.token(n,a,b),self.token(n,c,b),self.token(n,a,d),self.token(n,c,d)])
        x=self.full(torch.tensor(kinds,device='cuda'))
        out=[]
        cache=None
        for j in range(4):
            r=self.s.m(x,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=r.past_key_values
            x=r.logits[:,-1].argmax(-1,keepdim=True)
            out.append(x)
        return torch.cat(out,1).unflatten(0,(self.n,4))
    def run(self,rows,spec):
        self.n=len(rows)
        z=self.inputs(rows)
        self.sources(z)
        p=torch.tensor(self.s.template,device='cuda')[None].repeat(self.width*4*self.n,1)
        self.cache=self.s.m.model(p,use_cache=True).past_key_values
        v=list(spec.values())
        result=torch.cat([self.decode(z,v[j:j+self.width])for j in range(0,len(v),self.width)])
        del self.cache
        for k,(src,o,r)in enumerate(v):
            if o=='sham':assert torch.equal(result[0],result[k])
        clean=self.validation(rows)
        return result.transpose(0,1).tolist(),clean.tolist()

@torch.inference_mode()
def main(bs,width,pilot=False):
    s=Model(PREFIX)
    exp=Intervention(s,width)
    spec=designs()
    rows=cases()
    out=dict(meta=metadata(),prefix=PREFIX,bs=bs,width=width,plans=spec,rows=rows,ids=[],clean=[])
    for j in range(0,len(rows),bs):
        piece=rows[j:j+bs]
        x,y=exp.run(piece,spec)
        out['ids'].extend(x)
        out['clean'].extend(y)
        if j%(bs*4)==0:print(j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        if pilot:return
    archive(ROOT/'data'/'cross.json.gz',out)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]),'pilot'in sys.argv)
