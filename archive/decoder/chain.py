"""Compute all operand signals from embeddings in a constant prompt, with NumPy."""

import argparse
from pathlib import Path

import numpy as np

from from_weights import GROUP, PREFIX, STEPS, Full, show
from upper_cpu import default_weights, mlp, norm

PROMPTS={"original":PREFIX, "new":"87*3=261\n21*4=84\n58*6=348\n"}
BACKGROUND={"small":(24,5), "large":(86,9)}
LATER={18:(12,), 19:(3,), 22:(0,3,4,6)}
SIX=(0,1,2,7,14,15)
FOUR=((11,"T"),(10,"U"),(11,"U"),(7,"R"))
ALL=tuple((h,p) for p in "TUR" for h in range(14))
# Frozen development choices. choice_report checks these against the full
# cost recurrence. No development observations are needed for inference.
SELECTED={
    "p90":((11,), (8,10,11), (7,8)),
    "p95":((8,11), (0,8,10,11), (7,8)),
    "p99":((0,8,11), (0,6,8,10,11,12), (0,7,8,10)),
    "p999":((0,8,10,11,13), (0,6,7,8,10,11,12,13), (0,6,7,8,10,11,12)),
}
FROZEN={k:tuple((h,p) for p,heads in zip("TUR",v,strict=True) for h in heads)
        for k,v in SELECTED.items()}
PLANS=("selected","live","all","constant","none_later","rest","no22","no20",
       "only20","no_R","H8","add8","no_T","no_U","keys","values","cut",
       "cut_no_T","six_lower")


class Source:
    """Two streams at the selected position, intervened and fixed."""

    def __init__(self,model):
        self.model=model

    def head(self,z,pos,q,cache,h):
        if z==0:
            w=self.model.layers[z]
            self.attention=h[:self.n].reshape(self.n,-1)@w["self_attn.o_proj.weight"].T
        if self.restrict and 1<=z<16:
            h[:self.n]=h[self.n:]
        return h

    def mlp(self,z,pos,w,x,write):
        if z==0:
            # Only the MLP sees the requested embedding. Its output
            # is added to the original skip containing the fixed token.
            a=self.model.embed[self.ids]+self.attention
            write[:self.n],_=mlp(norm(a,w["post_attention_layernorm.weight"]),w)
        if self.restrict and z<16 and z not in SIX:
            write[:self.n]=write[self.n:]
        return write

    def send(self,base,changes,restrict=False):
        """Each change has a position, a fixed token and a vector of requested digits."""
        self.n=len(changes[0][3])
        self.restrict=restrict
        store=base.copy()
        result={}
        for name,position,token,digit in changes:
            self.ids=np.asarray(digit)+15
            self.model.step(store,position,np.full(2*self.n,token),path=self)
            result[name]=store[16,:,:self.n,:,position].copy()
        return result


class Edges:
    """Allow only the chosen operand reads, starting at the equals sign."""

    def __init__(self,source,locations,plan,step_right,edges=None,observe=None):
        if plan not in PLANS:
            raise ValueError(plan)
        self.positions=locations
        self.source=source
        self.n=source["R"].shape[1]
        self.step_right=step_right
        self.plan=plan
        self.edges=FOUR
        if plan=="all":self.edges=ALL
        if plan=="constant":self.edges=()
        if plan in ("no_T","no_U","no_R","cut_no_T"):
            self.edges=tuple(q for q in FOUR if q[1]!=plan[-1])
        if plan=="H8":self.edges=(*FOUR[:3],(8,"R"))
        if plan=="add8":self.edges=(*FOUR,(8,"R"))
        if edges is not None:
            assert len(set(edges))==len(edges) and set(edges).issubset(ALL)
            self.edges=tuple(edges)
        self.observe=observe
        self.edit=sorted({i for i,p in self.edges})
        self.later={}
        for z in range(17,24):
            choice=LATER.get(z,())
            if plan in ("live","all"):choice=range(14)
            if plan=="rest":choice=[i for i in range(14) if i not in choice]
            if plan=="none_later" or plan=="no22" and z==22:choice=()
            self.later[z]=[i for i in range(14) if i not in choice]
        self.trace=[]

    def head(self,z,pos,q,cache,h):
        n=self.n
        if z==16 and self.edges:
            # Expand only the addressed heads, keeping the grouped cache intact.
            use=self.edit
            bank=cache[z,:,:n,:,:pos+1].take(GROUP[use],axis=2)
            t=pos-self.positions["R"]-1
            for i,role in self.edges:
                v=self.source[role]
                if role=="R" and self.step_right is not None:
                    v=self.step_right[t]
                c=use.index(i)
                site=self.positions[role]
                if self.plan!="values":bank[0,:,c,site]=v[0,:,GROUP[i]]
                if self.plan!="keys":bank[1,:,c,site]=v[1,:,GROUP[i]]
            k,v=bank
            energy=(q[:n,use,None,:]@k.swapaxes(-1,-2))*np.float32(.125)
            p=np.exp(energy-energy.max(-1,keepdims=True))
            p/=p.sum(-1,keepdims=True)
            h[:n,use]=(p@v).squeeze(2)
            self.trace.append({str(i)+p0:float(p[0,use.index(i),0,self.positions[p0]])
                               for i,p0 in self.edges})
            if self.observe is not None:
                self.observe(self,pos,q[:n],cache,h[:n])
        if z>16:
            locked=self.later[z]
            if locked:
                h[:n,locked]=h[n:,locked]
        return h

    def mlp(self,z,pos,w,x,write):
        if z>=16:
            if self.plan=="no20" and z==20 or self.plan=="only20" and z!=20:
                write[:self.n]=write[self.n:]
        return write


class Chain:
    """Calculate operand K,V pairs online and generate from the constant question."""

    def __init__(self,model,background):
        self.model=model
        self.background=background
        fixed,base_b=BACKGROUND[background]
        self.text=f"{fixed}*{base_b}="
        self.fixed=model.prompt([(fixed,base_b)])
        self.t=len(model.prefix)
        self.loc={"T":self.t,"U":self.t+1,"R":self.fixed.r}
        self.tokens=dict(zip("TUR",(15+fixed//10,15+fixed%10,15+base_b),strict=True))

    def inputs(self,rows,extras=True):
        n=len(rows)
        left,b=np.array(rows,dtype=int).T
        if not ((10<=left)&(left<=99)&(1<=b)&(b<=9)).all():
            raise ValueError("Use two-digit left numbers and multipliers from 1 through 9")
        base=self.model.allocate(n*2)
        base[:]=self.fixed.cache

        def event(site,digits):
            return site,self.loc[site],self.tokens[site],digits

        src=Source(self.model)
        first,second,right=event("T",left//10),event("U",left%10),event("R",b)
        out=src.send(base,[first,second])
        out.update(src.send(base,[right]))
        if extras:
            out["cut"]=src.send(base,[second])["U"]
            out["six_lower"]=src.send(base,[right],restrict=True)["R"]
        return out

    def decode(self,inputs,plan="selected",right_at=None,*,edges=None,observe=None):
        data=inputs.copy()
        if plan in ("cut","cut_no_T"):data["U"]=data["cut"]
        if plan=="six_lower":data["R"]=data["six_lower"]
        source=None
        if right_at is not None:
            if len(right_at)!=4 or not all(1<=int(j)<=9 for j in right_at):
                raise ValueError("Use four multipliers between 1 and 9")
            # Generate the alternative R inputs from exactly the same fixed question.
            n=data["R"].shape[1]
            src=Source(self.model)
            base=self.model.allocate(2*n)
            base[:]=self.fixed.cache
            def choose(d):
                return src.send(base,[("R",self.loc["R"],self.tokens["R"],np.full(n,int(d)))])["R"]
            source=[choose(d) for d in right_at]
        path=Edges(data,self.loc,plan,source,edges,observe)
        n=path.n
        past=self.model.allocate(2*n)
        past[:]=self.fixed.cache
        ids=np.full(n,28)
        tokens,gaps=[],[]
        for t in range(STEPS):
            last=self.model.step(past,self.fixed.r+1+t,np.tile(ids,2),path=path)
            logits=norm(last[:n],self.model.gain)@self.model.embed.T
            assert logits.dtype==np.float32 and np.isfinite(logits).all()
            ids=logits.argmax(-1)
            top=logits[np.arange(n),ids].copy()
            logits[np.arange(n),ids]=-np.inf
            tokens.append(ids)
            gaps.append(top-logits.max(-1))
        return np.stack(tokens,1),np.stack(gaps,1),path.trace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("left",type=int)
    p.add_argument("multiplier",type=int)
    p.add_argument("--background",choices=BACKGROUND,default="small")
    p.add_argument("--demos",choices=PROMPTS,default="original")
    p.add_argument("--plan",choices=(*PLANS,*FROZEN,*(k+"_live" for k in FROZEN)),default="selected")
    p.add_argument("--right-at",help="Use e.g. 3666 to change just the first read")
    p.add_argument("--trace",action="store_true")
    p.add_argument("--weights",type=Path,default=default_weights())
    a=p.parse_args()
    model=Full(a.weights,PROMPTS[a.demos])
    branch=Chain(model,a.background)
    inputs=branch.inputs([(a.left,a.multiplier)])
    edges=FROZEN.get(a.plan.removesuffix("_live"))
    path=a.plan if edges is None else ("live" if a.plan.endswith("_live") else "selected")
    out,gaps,trace=branch.decode(inputs,path,a.right_at,edges=edges)
    print("Fixed prompt",repr(PROMPTS[a.demos]+branch.text))
    print("Requested digits",a.left,a.multiplier,"through M0")
    if a.right_at:print("Successive R inputs",a.right_at)
    print("Generated",show(out[0]))
    if a.trace:
        for t in range(STEPS):
            reads=" ".join(f"{k}={v:.3f}" for k,v in trace[t].items()) if trace else ""
            print(t,show(out[0,t:t+1]),f"gap={gaps[0,t]:.3f}",reads)


if __name__=="__main__":main()
