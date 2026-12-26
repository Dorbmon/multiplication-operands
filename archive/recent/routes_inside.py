"""Independently expose the convolution and state update to the alternative tens."""
import sys,time
from contextlib import ExitStack
from unittest.mock import patch
import torch
from inside import Trace,SITES,att_source
from inside_plan import transitions,metrics
from route_parts import two,plans,pack,unpack,SOFT,STATE,Q,K,V
from batches import Resume
from short_sequence import followup_model
from runtime import archive

class Parts(Trace):
    def __init__(self,s,where,arms):
        super().__init__(s,where,arms)
        self.bits={}
        for i,l in enumerate(s.layers[:where]):
            self.bits[i]={b:torch.tensor([int(bool(mask[i]&b))for mask in arms.values()],device='cuda')
                              for b in [Q,K,V,STATE,SOFT]}
            self.sources[i]=self.bits[i][SOFT] if hasattr(l,'self_attn') else torch.zeros_like(self.bits[i][STATE])
    def replace(self,x,b):
        g=self.group(x.clone())
        g[2:,:,-2]=g[:2,:,-2].index_select(0,self.bits[self.i][b])
        return g.flatten(0,1)
    def convolution(self,a,h,i):
        self.i=i
        chunks=h.split((a.key_dim,a.key_dim,a.value_dim),dim=-1)
        return torch.cat([self.replace(t,b)for t,b in zip(chunks,[Q,K,V])],-1)
    def install(self,add):
        super().install(add)
        for i,l in enumerate(self.s.layers[:self.site]):
            if hasattr(l,'linear_attn'):
                a=l.linear_attn
                add(a.in_proj_qkv,lambda m,u,h,a=a,i=i:self.convolution(a,h,i))
    def vals(self,rows):
        mods={sys.modules[type(l.linear_attn).__module__]for l in self.s.layers[:self.site]if hasattr(l,'linear_attn')}
        assert len(mods)==1
        mod,=mods
        fn=mod.torch_chunk_gated_delta_rule
        seen=[]
        def update(q,k,v,*a,**kw):
            seen.append(self.i)
            assert not a and kw['initial_state']is None and not kw['output_final_state']
            q,k,v=[self.replace(t,STATE)for t in [q,k,v]]
            for name in ['g','beta']:kw[name]=self.replace(kw[name],STATE)
            return fn(q,k,v,*a,**kw)
        with patch.object(mod,'torch_chunk_gated_delta_rule',update):
            z=super().vals(rows)
        assert seen==[i for i in range(self.site)if hasattr(self.s.layers[i],'linear_attn')]
        self.z=z
        return z
    def run(self,rows):
        metrics=super().run(rows)
        t=self.z.transpose(0,1).contiguous().cpu().numpy()
        metrics['packed']=[pack(x)for x in t]
        del self.z
        return metrics

@torch.inference_mode()
def main(key,bs):
    import base64
    s=followup_model(key)
    chosen=two(key)
    site=SITES[key][0]
    arms=plans(site,chosen)
    exp=Parts(s,site,arms)
    out={'chosen':chosen}
    for tag in ['dev','test']:
        rows=transitions(tag)
        d=dict(meta=s.meta(),label=tag,site=site,bs=bs,rows=rows,plans=arms,stats=[],delta=[],values=[],packed=[])
        store=Resume(key+'_routes_inside_'+tag,d,['route_parts','routes_inside','inside','inside_plan','fixed_plan'])
        for j in range(0,len(rows),bs):
            part=rows[j:j+bs]
            batch=part+[part[0]]*(bs-len(part))
            y=store(j,lambda:exp.run(batch))
            for k,x in y.items():d[k].extend(x[:len(part)])
            if j%(10*bs)==0:print(key,tag,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        d['packed']=base64.b64encode(b''.join(base64.b64decode(v) for v in d['packed'])).decode()
        assert unpack(d).shape[:2]==(len(rows),len(arms)+2)
        m=metrics(d)
        print(key,tag,sorted((round(q['error'],4),k)for k,q in m.items())[:14],flush=True)
        out[tag]=d
    archive(key+'_routes_inside',out)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
