"""What changes when the late heads read E in a different multiplication?"""
import sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent/'decomposition'),str(ROOT.parent/'circuit')]
from exchange import Frozen,Prefix,onehot
from panel import cases
from engine import metadata,archive,hooks
from grid import chunks

class DonorCache(Prefix):
    def __init__(self,bank,base,alt,sites,mode):
        super().__init__(bank,base)
        self.alt=alt
        self.sites=sites
        self.mode=mode
    def update(self,k,v,i,kw):
        keys,values=super().update(k,v,i,kw)
        if i in self.sites:
            # At the tens query the appended last entry is the hundreds
            # token. The equals sign is exactly one entry earlier.
            if 'k' in self.mode:keys[:,:,-2]=self.bank[i][0][self.alt,:,-1]
            if 'v' in self.mode:values[:,:,-2]=self.bank[i][1][self.alt,:,-1]
        return keys,values

def run(s,idx):
    a,b=onehot(idx).T
    ref={}
    arms={}
    def predict(label,sites,mode='kv',heads=None):
        i=min(sites)
        x=s.bank[i][a,None].bfloat16()
        past=DonorCache(s.cache,a,b,sites,mode)
        with hooks() as add:
            if label=='same':
                def capture(m,args):ref['h']=args[0].clone()
                add(s.s.layers[22].self_attn.o_proj,capture,pre=True)
            if heads is not None:
                assert sites==[22]
                def restrict(m,args):
                    z=ref['h'].clone().unflatten(-1,(14,64))
                    z[:,:,list(heads)]=args[0].unflatten(-1,(14,64))[:,:,list(heads)]
                    return (z.flatten(-2),)
                add(s.s.layers[22].self_attn.o_proj,restrict,pre=True)
            for j in range(i,24):
                x=s.s.layers[j](x,position_embeddings=s.pos,past_key_values=past)
        logits=s.s.m.lm_head(s.s.m.model.norm(x[:,0]))
        arms[label]=logits.argmax(-1).tolist()

    predict('same',[22],'')
    assert arms['same']==s.prefix[a,1].tolist()
    for layer in range(16,24):predict('both'+str(layer),[layer])
    predict('all',list(range(16,24)))
    predict('V',[22],'v')
    predict('K',[22],'k')
    predict('selected',[22],'v',(4,6,0))
    predict('selectedKV',[22],'kv',(4,6,0))
    predict('rest',[22],'v',tuple(h for h in range(14) if h not in (4,6,0)))
    for h in [4,6,0]:predict('H'+str(h),[22],'v',(h,))
    return arms

@torch.inference_mode()
def main():
    s=Frozen()
    ps=cases(False)
    out=dict(meta=metadata(),bs=256,facts=s.rows,clean=s.clean.tolist(),pairs=ps,ids={})
    for i,part in enumerate(chunks(ps,256)):
        for k,v in run(s,part).items():out['ids'].setdefault(k,[]).extend(v)
        print(i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(ROOT/'data/terms.json.gz',out)
if __name__=='__main__':main()
