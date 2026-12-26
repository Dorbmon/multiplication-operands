"""At which MLP can two independent reads first meet?"""
import sys,time
import torch
from run import Reader
from design import SITES,grid,BACKGROUNDS,PROMPTS,variants,name,arm,save,load
from cross_read import decompose
from fixed_input import lookups
from interchange import hooks
from runtime import Model
from repeat import set_prefix

class Merges(Reader):
    def tables(self):
        # The right table always runs through the selected pair of heads.
        # L uses all heads. Head residuals are bfloat16 before o_proj.
        ordinary,both=self.inputs(variants(self.model.key)['pair'])
        o=ordinary.float()
        l=o[1:91]
        r=o[91:]
        ref=o[0]
        a=l.mean(0)-ref
        b=r.mean(0)-ref
        mean=torch.cat([(ref+a+b)[None],l+b,r+a])
        z=mean[self.nums-9]+mean[90+self.mult]-mean[0]
        chk=l[self.nums-10]+r[self.mult-1]-ref
        assert torch.allclose(z,chk,atol=1.e-5,rtol=1.e-5)
        assert torch.equal(chk.bfloat16(),both)
        return dict(anchor=ordinary,mean=mean.bfloat16())
    def trace(self,t):
        s=self.model
        self.kw={}
        raw={i:{} for i in range(self.read,len(s.layers))}
        self.backgrounds={}
        for n,row in self.fill(t):
            def insert(m,a):
                v=a[0].clone()
                v[:,-1]=row
                return (v,)
            def keep(i,k,t):
                raw[i].setdefault(k,[]).append(t[:n,-1].clone())
            def post(i):
                def capture(m,a,kw,y):
                    self.kw[i]=kw
                    first=self.backgrounds.setdefault(i,y[:1].clone())
                    assert torch.equal(y[:,:-1],first[:,:-1].expand_as(y[:,:-1]))
                    keep(i,'post',y)
                return capture
            def branch(i):
                def capture(m,a,y):
                    keep(i,'z',a[0])
                    keep(i,'y',y)
                return capture
            with hooks()as add:
                add(self.att.o_proj,insert,pre=True)
                for i in raw:
                    layer=s.layers[i]
                    add(layer.post_attention_layernorm,lambda m,a,y,i=i:keep(i,'x',a[0]))
                    add(layer.mlp,branch(i))
                    add(layer,post(i),kw=True)
                s.m.model(self.x,use_cache=False)
        out={i:{k:torch.cat(v) for k,v in q.items()}for i,q in raw.items()}
        for i,q in out.items():
            q['last']=out[len(s.layers)-1]['post']
            assert torch.equal(q['x']+q['y'],q['post'])
        return out
    def run(self,base,prior,pilot):
        s=self.model
        def apply(layer,x):
            y=layer.mlp(layer.post_attention_layernorm(x))
            return x+y
        results={}
        for cut,rows in self.tables().items():
            bank=self.trace(rows)
            kw=self.kw
            total=0.
            trials=results[cut]={}
            for i,b in bank.items():
                if pilot and i!=self.merge:continue
                layer=s.layers[i]
                delta,_=decompose('all',b,layer.mlp)
                # Merge the pre-MLP residuals, then run the actual MLP.
                x=b['x'].float()
                padded=(x[self.nums-9]+x[90+self.mult]-x[0]).bfloat16()
                z=torch.cat([apply(layer,t).float()[:n] for n,t in self.fill(padded)])
                delta['before']=z-b['post'][0].float()
                total=total+(delta['mix']-delta['sum'])
                delta['through']=delta['sum']+total
                self.kw={j:k for j,k in kw.items()if j>i}
                self.background=self.backgrounds[i]
                q=trials[str(i)]={}
                for k in ['sum','mix','pre','before','through']:
                    call=self.replay(b,delta[k])
                    if cut=='anchor' and i==self.merge and k in ('sum','mix','pre'):
                        assert call==prior[k],(k,i)
                    if i==self.read and k=='through':assert call==q['mix']
                    if i==len(s.layers)-1:
                        assert call['ids']==call['direct']
                        assert call['logits']==call['direct_logits']
                    q[k]=call
                print(base,cut,i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        return results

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
            label=name(key,tag,a)
            data=load(label)
            assert data['meta']==s.meta() and data['bs']==bs
            t=Merges(s,v,bs,tab)
            z=t.run(label,data['runs']['pair']['results'],pilot)
            if pilot:
                print('pilot passed',flush=True)
                return
            save('merge_'+label,dict(meta=s.meta(),bs=bs,reference=v,site=SITES[key],
                                      grid=grid(),runs=z))
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3:])
