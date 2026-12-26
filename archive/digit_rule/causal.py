"""Native forward passes testing the independently chosen channels."""
import sys,time,hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'isolated'))
from merge import Merges
from design import SITES,BACKGROUNDS,PROMPTS
from runtime import Model
from fixed_input import lookups,source
from interchange import hooks
from repeat import set_prefix
from batches import Resume
from edits import K,PROPOSALS,standard,interventions,cases,write
from factors import Rule,TRAIN,name,ROOT
from panel import DEV

def rankings(s):
    r=Rule(name(s.key,'original','small'))
    masks=standard(s.key)
    dev=[(n,b)for n in range(10,100)if n//10 in DEV for b in range(1,10)]
    columns={i:[] for i in masks}
    with hooks() as add:
        for i in masks:
            def capture(m,a,i=i):columns[i].append(a[0][:,-1].float().clone())
            add(s.layers[i].mlp.down_proj,capture,pre=True)
        for j in range(0,270,54):s.m.model(s.batch(dev[j:j+54]),use_cache=False)
    data={}
    for count,(i,indices)in enumerate(masks.items()):
        variance=torch.cat(columns[i]).var(0).cpu().numpy().astype(float)
        gain=np.mean(r.w[:,count*r.width:(count+1)*r.width]**2,axis=0)
        k=len(indices['128'])
        data[i]=variance.tolist()
        indices['variance']=np.argsort(-variance,kind='stable')[:k].tolist()
        indices['weighted']=np.argsort(-gain*variance,kind='stable')[:k].tolist()
    return masks,data

def operand_tables(s,p,bs,masks):
    r=Rule(name(s.key,p,'small'))
    obs=lookups(s,90)
    engine=Merges(s,BACKGROUNDS['small'],bs,obs)
    bank=engine.trace(engine.tables()['mean'])
    data={}
    for i in masks:
        mlp=s.layers[i].mlp
        x=bank[i]['z'].float()
        g=mlp.act_fn(F.linear(x,mlp.gate_proj.weight.float()))
        u=F.linear(x,mlp.up_proj.weight.float())
        z=g*u
        g=g[1:]-g[:1]
        u=u[1:]-u[:1]
        assert np.array_equal(g.cpu().numpy(),r.raw['g'+str(i)])
        assert np.array_equal(u.cpu().numpy(),r.raw['u'+str(i)])
        c=masks[i]['128']
        data[i]=(g[:,c],u[:,c],z[91:,c])
    return data

def models(rows,tables):
    n,b,d=rows.T
    n,b,d=n-10,b-1,d-1
    out={}
    train=torch.tensor(TRAIN,device=rows.device)
    for i,(g,u,z) in tables.items():
        lg,lu=g[:90],u[:90]
        rg,ru=g[90:][d]-g[90:][b],u[90:][d]-u[90:][b]
        first=z[d]-z[b]
        mixed=lg[n]*ru+lu[n]*rg
        main=lg[train].mean(0)*ru+lu[train].mean(0)*rg
        total=first+mixed
        additive=first+main
        v=dict(estimate=total,left_wrong=first+lg[89-n]*ru+lu[89-n]*rg,right_only=first,
               additive=additive,centered=mixed-main,opposite=additive+main-mixed)
        v["adjusted"]=additive*(total.norm(dim=1,keepdim=True)/additive.norm(dim=1,keepdim=True).clamp_min(1.e-9))
        assert set(v)==set(PROPOSALS)
        out[i]=v
    return out

class Forward:
    def __init__(self,s,panel,masks,source):
        self.s,self.masks,self.source=s,masks,source
        self.panel=panel
        self.read,self.end,h,k=SITES[s.key]
        self.att=s.layers[self.read].self_attn
        heads=self.att.o_proj.in_features//self.att.head_dim
        self.unchanged=[i for i in range(heads)if i not in (h,k)]
        self.arms=interventions(panel)
        self.labels=list(self.arms)
        self.num=len(self.arms)
        self.changed=list(range(2,self.num))
        self.visited={k:i for i,k in enumerate(self.arms)}
        self.restrict=[i for i,(name,what)in enumerate(self.arms.items())
             if name in ('later','sham')or (what and what[0]in ('insert','predict'))]
        self.copy=list(range(self.num,2*self.num-2)) if panel=='free'else[0]*(self.num-2)
        self.count=2*self.num-2 if panel=='free'else self.num
        # Build the gather pattern once. For each channel, read the
        # current branch, the clean reference, or the unrestricted edit.
        self.indices={}
        self.columns={}
        self.proposal_masks={}
        for i,mask in masks.items():
            width=s.layers[i].mlp.down_proj.in_features
            which=np.arange(self.num)[:,None].repeat(width,1)
            prop=np.zeros((self.num,len(mask['128'])),dtype=np.int64)
            for t,(label,op)in enumerate(self.arms.items()):
                if not op:continue
                kind,size,*extra=op
                ids=slice(None) if size=='all'else mask[size]
                if kind in ('hold','predict','restore'):which[t,ids]=0
                elif kind=='insert':which[t,ids]=self.visited['read']
                elif kind in ('only','copy'):
                    which[t]=0
                    which[t,ids]=t if kind=='only'else self.visited['read']
                if extra:
                    assert mask[size]==mask['128'][:len(ids)]
                    prop[t,:len(ids)]=PROPOSALS.index(extra[0])+1
            self.indices[i]=torch.as_tensor(which,device='cuda')
            self.columns[i]=torch.as_tensor(mask['128'],device='cuda',dtype=torch.long)
            self.proposal_masks[i]=torch.as_tensor(prop,device='cuda')
    def group(self,x):return x.unflatten(0,(self.count,self.n))
    def v(self,m,a,h):
        z=self.group(h.clone())
        z[2:self.num,:,self.s.r]=z[1,:,self.s.r]
        return z.flatten(0,1)
    def heads(self,m,a):
        z=self.group(a[0].clone()).unflatten(-1,(-1,self.att.head_dim))
        ref=z[self.copy]
        pos=self.s.e
        q=z[2:self.num]
        q[:,:,pos-1]=ref[:,:,pos-1]
        q[:,:,pos:,self.unchanged]=ref[:,:,pos:,self.unchanged]
        z[self.restrict,:,pos]=z[0,:,pos]
        z[self.visited['sham']]=z[self.copy[self.visited['sham']-2]]
        return (z.flatten(-2).flatten(0,1),)
    def modify(self,i,v):
        z=self.group(v[0].clone())
        pos=self.s.e
        cur=z[:,:,pos]
        ref=cur[0]
        donor=cur[self.visited['read']]
        gather=self.indices[i][:,None,:].expand(-1,self.n,-1)
        changed=torch.gather(cur,0,gather)
        idx=self.columns[i]
        changed[:,:,idx]=(changed[:,:,idx].float()+self.addition[i]).bfloat16()
        cur[:self.num]=changed
        assert torch.equal(cur[self.visited['sham']],ref)
        assert torch.equal(cur[self.visited['hold_all']],ref)
        assert torch.equal(cur[self.visited['insert_all']],donor)
        return (z.flatten(0,1),)
    def trial(self,part):
        self.n=len(part)
        s=self.s
        x=s.batch([(n,b)for n,b,d in part]).repeat(self.count,1)
        self.group(x)[1]=s.batch([(n,d)for n,b,d in part])
        self.proposed=models(torch.tensor(part,device='cuda'),self.source)
        self.addition={}
        for i,data in self.proposed.items():
            rows=torch.stack([torch.zeros_like(data['estimate']),*[data[k] for k in PROPOSALS]])
            self.addition[i]=rows.gather(0,self.proposal_masks[i][:,None].expand(-1,self.n,-1))
        scores=[]
        with hooks()as add:
            add(source(self.att),self.v)
            add(self.att.o_proj,self.heads,pre=True)
            for i in self.masks:
                add(s.layers[i].mlp.down_proj,lambda m,a,i=i:self.modify(i,a),pre=True)
            for _ in range(1 if self.panel=='first'else 4):
                z=s.m.model(x,use_cache=False).last_hidden_state
                raw=s.m.lm_head(z[:,-1].contiguous())
                logits=self.group(raw)
                ids=logits.argmax(-1)
                scores.append(logits[:self.num,:,s.digits].float())
                if self.panel=='free':
                    ids[self.num:]=ids[2:self.num]
                x=torch.cat([x,ids.reshape(-1,1)],1)
        pred=self.group(x)[:self.num,:,s.e+1:]
        q=torch.stack(scores,2)
        for a in (pred,q):
            assert torch.equal(a[self.visited['sham']],a[0])
            assert torch.equal(a[self.visited['later'],:,0],a[0,:,0])
        return dict(ids=pred.tolist(),logits=q.tolist())

@torch.inference_mode()
def main(key,first_bs,free_bs,tags):
    torch.set_float32_matmul_precision('highest')
    s=Model(key)
    masks,stats=rankings(s)
    code=hashlib.sha256()
    for f in ['digit_rule/causal','digit_rule/edits','digit_rule/factors','isolated/merge',
              'isolated/design','isolated/run','expert/plan']:
        code.update((ROOT.parent/(f+'.py')).read_bytes())
    for p in tags or list(PROMPTS):
        pilot=p=='pilot'
        tag='original'if pilot else p
        set_prefix(s,PROMPTS[tag])
        source_bs=54 if key=='q25'else 48
        basis=operand_tables(s,tag,source_bs,masks)
        for panel,bs in [('first',first_bs),('free',free_bs)]:
            label='edit_'+key+'_'+tag+'_'+panel
            if not pilot and (ROOT/'data'/(label+'.json.gz')).is_file():continue
            rows=cases(panel)
            if pilot:rows=rows[:bs+1]
            engine=Forward(s,panel,masks,basis)
            out=dict(meta=s.meta(),table_bs=source_bs,bs=bs,masks=masks,arms=engine.arms,
                     variance=stats,cases=rows)
            stage=Resume(label+('_pilot'if pilot else''),dict(out,hash=code.hexdigest()),
                 ['fixed_input','fixed_plan','repeat','scoring','matched'])
            out['parts']=[]
            for j in range(0,len(rows),bs):
                v=stage(j,lambda:engine.trial(rows[j:j+bs]))
                out['parts'].append(v)
                if j%(10*bs)==0:
                    print(label,j,len(rows),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
            if not pilot:write(label,out)
            else:print('pilot passed',panel,flush=True)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])
