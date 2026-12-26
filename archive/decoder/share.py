"""Try the weight-defined H7 and H8 intervention with the original model on a CPU."""
import argparse
from pathlib import Path
import numpy as np

from common_plan import plans
from cutset import Full, PROMPTS
from from_weights import grouped, norm, show
from replay_cutset import record
from upper_cpu import default_weights


class BeforeProjection:
    def __init__(self,model,rule,r,dv):
        w = model.layers[16]["self_attn.o_proj.weight"][:,448:576].astype("f8")
        a,b = np.split(w,2,axis=1)
        # Use a pseudoinverse instead of the main implementation's QR basis.
        d = a+b if rule.space=="opposite" else a-b
        self.shrink = np.linalg.pinv(d)
        self.invert = np.linalg.pinv(w)
        self.w,self.d = w,d
        self.rule = rule
        self.right = r
        self.dv = dv.astype("f8")
        self.errors = []

    def head(self,z,pos,q,cache,h):
        if z != 16:
            return h
        r = self.right
        _,p = grouped(q,*cache[z,:,:,:,:pos+1])
        x = np.concatenate([self.dv*p[:,i,r,None]*(str(i) in self.rule.heads)
                            for i in (7,8)],axis=1)
        before = x @ self.w.T
        diff = (before @ self.shrink.T) @ self.d.T
        out = before
        if self.rule.part:
            out = diff if self.rule.part=="rest" else before-diff
        if self.rule.matched:
            out = out*(np.linalg.norm(before,axis=1)/np.linalg.norm(out,axis=1))[:,None]
        coeffs = out @ self.invert.T
        self.errors.append(float(np.max(np.abs(coeffs @ self.w.T - out))))
        h[:,7:9] += coeffs.reshape(-1,2,64).astype("f4")
        return h

    def mlp(self,z,pos,w,x,write):
        return write


def generate(src,dv,key):
    m,r = src.model,src.r
    path = BeforeProjection(m,plans(False)[key],r,dv)
    cache = src.cache.copy()
    token = np.full(len(dv),28)
    ids,gap = [],[]
    for pos in range(r+1,r+5):
        last = m.step(cache,pos,token,path=path)
        logits = norm(last,m.gain)@m.embed.T
        token = logits.argmax(1)
        top = logits[np.arange(len(token)),token]
        logits[np.arange(len(token)),token] = -np.inf
        ids.append(token)
        gap.append(top-logits.max(1))
    assert len(path.errors)==4 and max(path.errors)<1.e-9
    return dict(**record(np.stack(ids,1),np.stack(gap,1)),worst=max(path.errors))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left",type=int,help="two-digit left operand")
    p.add_argument("old",type=int,help="multiplier in the unedited question")
    p.add_argument("new",type=int,help="desired multiplier")
    p.add_argument("--prefix",choices=list(PROMPTS),default="original")
    p.add_argument("--weights",type=Path,default=default_weights())
    a = p.parse_args()
    if a.old==a.new or not (10<=a.left<=99 and 1<=a.old<=9 and 1<=a.new<=9):
        p.error("Use a left number from 10 to 99 and two different multipliers from 1 to 9.")
    m = Full(a.weights,PROMPTS[a.prefix])
    h = m.prompt([(a.left,a.old),(a.left,a.new)])
    src = h.select([0])
    dv = h.state["v"][1:,1]-h.state["v"][:1,1]
    y,gap = h.run()
    def display(name,row,margin):
        end = row.index(198)+1 if 198 in row else len(row)
        print(f"{name:32} {show(row[:end]):12} {min(margin[:end]):8.4f}")
    print(f"Prompt {a.left} * {a.old}    Source {a.left} * {a.new}    Examples {a.prefix}")
    print(f"{'Intervention':32} {'Answer':12} {'Min gap':>8}")
    for i,name in enumerate(("Ordinary prompt","Ordinary source")):
        display(name,y[i].tolist(),gap[i])
    for name,key in (("H7","7"),("H8","8"),("Both","78"),("Common","78_one_common"),
                     ("Remainder","78_one_rest"),("Common, matched length","78_one_common_size"),
                     ("Remainder, matched length","78_one_rest_size"),
                     ("Opposite, matched length","78_opposite_common_size")):
        obs = generate(src,dv,key)
        display(name,obs["ids"][0],obs["gap"][0])


if __name__=="__main__":
    main()
