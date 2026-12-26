"""Direct greedy decoding with independent operand sources at two softmax layers."""
import sys,time
import torch
from short_sequence import followup_model
from runtime import archive
from interchange import hooks
from panel import ALT_PREFIX,rectangles,extra_rectangles
from scoring import load,Scores,rank_heads

def set_prefix(s,prefix):
    s.prefix=prefix
    s.r=len(s.encode(s.prefix+'37*'))+len(s.bos)
    s.e=s.r+1
    s.batch([(37,9)],[333])

ROLES={
  'sham':('',''),'first':('TUR',''),'last':('','TUR'),
  'T':('TUR','T'),'U':('TUR','U'),'R':('TUR','R'),
  'TU':('TUR','TU'),'UR':('TUR','UR'),'TR':('TUR','TR'),
  'full':('TUR','TUR'),'L':('TU','TU'),'Y2':('R','R'),
  'L1':('TU',''),'Y1':('R',''),'E':('TUR','TUR'),'later':('TUR','TUR'),
}

class Repeated:
    def __init__(self,s,i,j):
        assert i<j
        self.s=s
        self.sites=(i,j)
        self.pos=dict(T=s.r-3,U=s.r-2,R=s.r)
        self.edits=ROLES
        self.names=['B','X','Y','J']+list(self.edits)
        self.k={a:r for r,a in enumerate(self.names)}
        self.extra=[]
    def group(self,x):return x.unflatten(0,(len(self.names)+len(self.extra),self.n))
    def at_values(self,t,h):
        x=self.group(h.clone())
        for name,ops in self.edits.items():
            for role in ops[t]:
                col=self.pos[role]
                x[self.k[name],:,col]=x[2 if role=='R' else 1,:,col]
        if 'sham' in self.k:
            for pos in self.pos.values():x[self.k['sham'],:,pos]=x[0,:,pos]
        return x.flatten(0,1)
    def at_output(self,t,args):
        x=self.group(args[0].clone())
        x[4:,:,:self.s.e]=x[:1,:,:self.s.e]
        if t==1 and 'E' in self.k:
            # Same history as the condition being measured, with only
            # the block 19 source change in the comparison row.
            x[self.k['E'],:,self.s.e+1:]=x[self.k['E_ref'],:,self.s.e+1:]
            x[self.k['later'],:,self.s.e]=x[self.k['later_ref'],:,self.s.e]
        return (x.flatten(0,1),)
    def install(self,add):
        for t,site in enumerate(self.sites):
            att=self.s.layers[site].self_attn
            add(att.v_norm if hasattr(att,'v_norm') else att.v_proj,lambda m,a,h,t=t:self.at_values(t,h))
            add(att.o_proj,lambda m,a,t=t:self.at_output(t,a),pre=True)
    def generate(self,part):
        self.n=len(part)
        s=self.s
        groups=list(zip(*[[(n,b),(m,b),(n,d),(m,d)] for n,b,m,d in part]))
        ids=s.batch(groups[0]).repeat(len(self.k),1)
        for j in range(1,4):self.group(ids)[j]=s.batch(groups[j])
        with hooks() as add:
            self.install(add)
            for _ in range(4):
                y=self.group(s.m(ids,use_cache=False,logits_to_keep=1).logits[:,-1].argmax(-1))
                for ref,arm in self.extra:y[self.k[ref]]=y[self.k[arm]]
                ids=torch.cat((ids,y.flatten()[:,None]),1)
        out=self.group(ids)[:,:,s.e+1:]
        assert torch.equal(out[0],out[self.k['sham']])
        return {k:out[j].tolist() for j,k in enumerate(self.names)}

class TwoSite(Repeated):
    def __init__(self,s,i,j):
        super().__init__(s,i,j)
        self.edits=dict(self.edits)
        for arm in ['E','later']:
            ref=arm+'_ref'
            self.extra.append((ref,arm))
            self.edits[ref]=self.edits['first']
            self.k[ref]=len(self.k)

@torch.inference_mode()
def main(key,bs,phases,kind=TwoSite,label='repeat'):
    assert key in ['q35m','q35b']
    s=followup_model(key)
    dev=Scores(load(key+'_dev'))
    i=dev.select()['full']
    j=rank_heads(dev,Scores(load(key+'_heads')))[i]['receiver']
    assert (i,j)==(19,23)
    for phase in phases:
        if phase=='extra':
            cases=extra_rectangles()
            set_prefix(s,ALT_PREFIX)
        else:
            assert phase=='original'
            cases=rectangles()
            set_prefix(s,dev.o['meta']['prefix'])
        exp=kind(s,i,j)
        out=dict(meta={**s.meta(),'prefix':s.prefix},cases=cases,bs=bs,sites=[i,j],phase=phase,ids={},
                 plan=exp.edits,references=exp.extra)
        for off in range(0,len(cases),bs):
            part=cases[off:off+bs]
            for role,vals in exp.generate(part).items():out['ids'].setdefault(role,[]).extend(vals)
            print(key,phase,off,len(part),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        archive(key+'_'+label+'_'+phase,out)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3:])
