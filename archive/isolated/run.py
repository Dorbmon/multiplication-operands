"""An isolated first-digit circuit from the two read tables and one local product."""
import sys,time
import torch
from design import SITES,grid,BACKGROUNDS,PROMPTS,variants,name,arm,save
from cross_read import decompose
from fixed_input import lookups,source
from interchange import hooks
from runtime import Model
from repeat import set_prefix

class Reader:
    def __init__(self,s,anchor,bs,lookup):
        self.model,self.bs=s,bs
        self.read,self.merge,self.h,self.j=SITES[s.key]
        self.att=s.layers[self.read].self_attn
        self.layer=s.layers[self.merge]
        self.x=s.batch([anchor]).expand(bs,-1).contiguous()
        self.kw={}
        self.nums,self.mult=torch.tensor(grid(),device='cuda').T
        self.look=lookup[self.read]
        self.head=self.messages()
    def fill(self,z):
        x=z.split(self.bs)
        for row in x:
            n=len(row)
            if n<self.bs:row=torch.cat((row,row[0:1].expand(self.bs-n,*row.shape[1:])))
            yield n,row
    def messages(self):
        # z[0] is the ordinary attention output before projection.
        # z[1:91] uses a left value table entry, z[91:] a right entry.
        s=self.model
        messages=[]
        l=s.r-3
        for n,ids in self.fill(torch.arange(100,device='cuda')):
            def insert(m,a,h):
                v=h.clone()
                flat=v.flatten(2)
                use=(0<ids)&(ids<=90)
                flat[use,l:l+2]=self.look['pair'][ids[use]-1].to(h)
                use=ids>90
                flat[use,s.r]=self.look['right'][ids[use]-91].to(h)
                return flat.view_as(h)
            def inspect(m,a):
                messages.append(a[0][:n,-1].clone())
            with hooks() as add:
                add(source(self.att),insert)
                add(self.att.o_proj,inspect,pre=True)
                s.m.model(self.x,use_cache=False)
        z=torch.cat(messages)
        z=z.unflatten(-1,(-1,self.att.head_dim))
        assert len(z)==100
        return z
    def inputs(self,choice):
        left,right=choice
        n=self.head.size(1)
        v=self.head.float()
        def mask(k):
            if k=='rest':k=[q for q in range(n)if q not in (self.h,self.j)]
            if k is None:k=list(range(n))
            a=torch.zeros((n,1),device=v.device)
            a[k]=1
            return a
        l=mask(left)*(v[1:91]-v[0])
        r=mask(right)*(v[91:]-v[0])
        table=v[0]+torch.cat([torch.zeros_like(v[:1]),l,r])
        joint=v[0]+l[self.nums-10]+r[self.mult-1]
        assert torch.equal(table.bfloat16().float(),table)
        return table.flatten(1).bfloat16(),joint.flatten(1).bfloat16()
    def score(self,h):
        m=self.model.m
        v=m.lm_head(m.model.norm(h.contiguous()))
        return v.argmax(-1),v[:,self.model.digits].float()
    def capture(self,z):
        s=self.model
        rows={k:[]for k in ('x','z','y','post','last','id','scores')}
        for n,item in self.fill(z):
            def keep(k,x):rows[k].append(x[:n].clone())
            def insert(m,a):
                v=a[0].clone()
                v[:,-1]=item
                return (v,)
            def check(m,a,y):
                if not hasattr(self,'background'):
                    self.background=y[:1].clone()
                assert torch.equal(y[:,:-1],self.background[:,:-1].expand_as(y[:,:-1]))
                keep('post',y[:,-1])
            with hooks()as add:
                add(self.att.o_proj,insert,pre=True)
                add(self.layer.post_attention_layernorm,lambda m,a,y:keep('x',a[0][:,-1]))
                add(self.layer.mlp,lambda m,a,y:(keep('z',a[0][:,-1]),keep('y',y[:,-1]))and None)
                add(self.layer,check)
                for j in range(self.merge+1,len(s.layers)):
                    def remember(m,a,kw,h,j=j):self.kw[j]=kw
                    add(s.layers[j],remember,kw=True)
                add(s.m.model.norm,lambda m,a:keep('last',a[0][:,-1]),pre=True)
                h=s.m.model(self.x,use_cache=False).last_hidden_state
            v=s.m.lm_head(h[:,-1].contiguous())
            keep('id',v.argmax(-1))
            keep('scores',v[:,s.digits].float())
        out={k:torch.cat(v)for k,v in rows.items()}
        assert torch.equal(out['x']+out['y'],out['post'])
        return out
    def replay(self,bank,delta):
        s=self.model
        w=bank['post'][0]
        final=bank['last'][0]
        result={k:[]for k in ('ids','logits','direct','direct_logits')}
        for n,v in self.fill(delta):
            t=self.background.expand(self.bs,-1,-1).clone()
            t[:,-1]=(w.float()+v).bfloat16()
            for j,kw in self.kw.items():t=s.layers[j](t,**kw)
            ids,logits=self.score(t[:,-1])
            fixed,fs=self.score((final.float()+v).bfloat16())
            for k,x in zip(result,(ids,logits,fixed,fs)):result[k].append(x[:n])
        return {k:torch.cat(z).tolist()for k,z in result.items()}
    def version(self,key,choice,pilot=False):
        table,both=self.inputs(choice)
        b=self.capture(table)
        joint=self.capture(both)
        delta,geometry=decompose(key,b,self.layer.mlp)
        delta['joint']=joint['post'].float()-b['post'][0].float()
        # For consistency every change is added to the same bfloat16
        # post-skip residual, before the last seven or three blocks.
        results={}
        for k in arm(key):
            if pilot and k not in ('joint','mix','background','center','rank2'):continue
            obs=self.replay(b,delta[k])
            if k=='background':
                assert obs['ids']==obs['direct']==[int(b['id'][0])]*len(grid())
                assert obs['logits']==obs['direct_logits']==[b['scores'][0].tolist()]*len(grid())
            if k=='joint':
                assert obs['ids']==joint['id'].tolist()
                assert obs['logits']==joint['scores'].tolist()
            results[k]=obs
        return dict(geometry=geometry,results=results,
              background=dict(id=int(b['id'][0]),logits=b['scores'][0].tolist()))
    def native(self):
        s=self.model
        preds=[]
        for n,row in self.fill(torch.tensor(grid())):
            x=s.batch(row.tolist())
            h=s.m.model(x,use_cache=False).last_hidden_state
            preds+=s.m.lm_head(h[:,-1].contiguous()).argmax(-1)[:n].tolist()
        return preds
@torch.inference_mode()
def main(key,bs,tags):
    torch.set_float32_matmul_precision('highest')
    s=Model(key)
    for p in tags or list(PROMPTS):
        pilot=p=='pilot'
        tag='original'if pilot else p
        set_prefix(s,PROMPTS[tag])
        tab=lookups(s,90)
        for a,v in BACKGROUNDS.items():
            t=Reader(s,v,bs,tab)
            data=dict(meta=s.meta(),bs=bs,lookup_bs=90,reference=v,site=SITES[key],grid=grid(),
                    clean=t.native(),roles=variants(key),runs={})
            for label,what in variants(key).items():
                trial=data['runs'][label]=t.version(label,what,pilot)
                print(key,tag,a,label,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
                if pilot:
                    print('pilot passed',flush=True)
                    return
            save(name(key,tag,a),data)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3:])
