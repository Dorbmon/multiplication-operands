"""Intervene in the weight-defined common part and its exact remainder."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from common_plan import construct, plans, STAGES, EFFECTS
from cutset import Bank, Full, PROMPTS, prefix
from eight import Generate, norm, rotary
from replay_cutset import digest
from replay_full import grid
from settings import DATA, test
from upper_cpu import REV, DIGEST, default_weights


def magnitude(x):
    return torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def centered(x):
    return x-x.mean(-1, keepdim=True)


class Compare(Generate):
    def __init__(self,m,device,bank):
        super().__init__(m,device)
        self.bank = bank
        self.off = bank.start
        self.e = self.off+4
        self.cs = [[self.tensor(a) for a in pair] for pair in m.cs]
        self.fixed = self.tensor(m.fixed[..., :self.off,:].copy())
        w = m.layers[16]["self_attn.o_proj.weight"]
        self.a,self.b = [w[:,h*64:(h+1)*64].copy() for h in (7,8)]
        self.full = self.tensor(w.T.copy()).reshape(14,64,896)
        split = construct(self.a,self.b)
        self.maps = {k:self.tensor(r["q"].astype("f4")) for k,r in split.items()}
        self.c = self.tensor(split["one"]["c"].astype("f4"))

    def prepare(self,background,diff):
        n = self.n = len(diff)
        self.mem = torch.empty((24,2,2*n,2,self.e+4,64),device=self.device)
        self.mem[...,:self.off,:] = self.fixed
        self.mem[:,:,:n,:,self.off:self.e,:] = self.tensor(background)
        self.mem[:,:,n:,:,self.off:self.e,:] = self.tensor(background)
        self.dv = self.tensor(diff)
        self.base = {h:self.dv@self.full[h] for h in range(7,14)}
        self.reconstruction = []

    def shift(self,weights,rule):
        if isinstance(rule,tuple):
            h,coeff = rule
            return self.base[h]*coeff, None
        h = rule.heads
        alpha = weights[:,7:9,self.e-1]
        a,b = alpha.split(1,dim=1)
        if h=="base":
            out = torch.zeros_like(self.base[7])
        elif h=="7":
            out = a*self.base[7]
        elif h=="8":
            out = b*self.base[8]
        elif h=="78":
            out = a*self.base[7]+b*self.base[8]
        elif h=="sum7":
            out = (a+b)*self.base[7]
        elif h=="sum8":
            out = (a+b)*self.base[8]
        elif h=="gain":
            out = 1.55*a*self.base[7]
        else:
            raise KeyError(h)
        raw = magnitude(out)
        change = out
        if rule.space:
            q = self.maps[rule.space]
            projected = (out @ q) @ q.T
            if rule.space=="one" and h=="78" and not rule.matched:
                formula = (a+b)*(self.dv @ self.c.T)
                self.reconstruction.append(torch.stack([(projected-formula).abs().max(),
                                                        (projected+(out-projected)-out).abs().max()]))
            change = projected if rule.part=="common" else out-projected
            if rule.matched:
                change = change*(raw/magnitude(change).clamp_min(1.e-20))
        return change, torch.cat((alpha, raw, magnitude(change)),1)

    def step(self,x,pos,rule,record=False):
        mem = self.mem
        n = self.n
        route = "" if isinstance(rule,tuple) else rule.route
        active = n*2 if route else n
        assert len(x)==active
        trail = {}
        for z,w in enumerate(self.layers):
            y = norm(x,w["input_layernorm.weight"])

            def project(kind):
                stem = "self_attn."+kind+"_proj."
                return (y@w[stem+"weight"].T+w[stem+"bias"]).reshape(active,-1,64)

            q = rotary(project("q"),self.cs[pos])
            mem[z,0,:active,:,pos] = rotary(project("k"),self.cs[pos])
            mem[z,1,:active,:,pos] = project("v")
            k,v = mem[z,:,:active,:,:pos+1].unbind(0)
            scores = (q.view(active,2,7,64)@k.transpose(-1,-2))*.125
            probs = torch.softmax(scores,-1)
            h = (probs@v).reshape(active,896)
            if z==22 and pos>self.e and getattr(self,"m20_hook",None) is not None:
                h=self.m20_hook(q,k,v,h,pos)
            att = h@w["self_attn.o_proj.weight"].T
            if z==16:
                delta,profile = self.shift(probs[:n].reshape(n,14,-1),rule)
                # Both copies have the same prefix up to this write on each
                # step, even if higher blocks have different cached histories.
                if route in ("only","direct"):
                    att[n:] += delta
                else:
                    att[:n] += delta
            x = x+att
            if record and z>=16:
                trail["A"+str(z)] = (att,x)
            u = x
            if z==20 and route:
                u = x.clone()
                if route in ("block","only"):
                    u[:n] = x[n:]
                else:
                    u[:n] += delta if route=="direct" else -delta
            y = norm(u,w["post_attention_layernorm.weight"])
            g = torch.nn.functional.silu(y@w["mlp.gate_proj.weight"].T)
            mlp = (g*(y@w["mlp.up_proj.weight"].T))@w["mlp.down_proj.weight"].T
            x = x+mlp
            if record and z>=16:
                trail["M"+str(z)] = (mlp,x)
        x = norm(x[:n],self.gain)
        if record:
            digits = centered(x@self.embed[15:25].T)
            trail["Digits"] = (digits,digits)
            assert tuple(trail) == STAGES
        return x,profile,trail

    def generate(self,rule):
        ids = torch.full((self.n,),28,device=self.device,dtype=torch.long)
        seq,gaps,profiles = [],[],[]
        for pos in range(self.e,self.e+4):
            x,profile,_ = self.step(self.embed[ids.repeat(2) if rule.route else ids],pos,rule)
            peaks,chosen = (x@self.embed.T).topk(2,dim=-1)
            ids = chosen[:,0]
            seq.append(ids)
            gaps.append(peaks[:,0]-peaks[:,1])
            profiles.append(profile)
        return torch.stack(seq,1),torch.stack(gaps,1),torch.stack(profiles,1)

    def effects(self):
        def response(rule):
            ids = torch.full((self.n,),28,device=self.device,dtype=torch.long)
            return self.step(self.embed[ids],self.e,rule,True)[2]
        rules = plans(True)
        plain = response(rules["base"])
        def compare(u,v):
            measures = []
            for key in STAGES:
                at = []
                for a,b,base in zip(u[key],v[key],plain[key],strict=True):
                    l,r = a-base,b-base
                    at.append(torch.stack(((l*l).sum(-1),(r*r).sum(-1),(l*r).sum(-1)),1))
                measures.append(torch.stack(at,1))
            return torch.stack(measures,1)
        out = [compare(response(rules["7"]),response(rules["8"]))]
        for coeff in (1.,.1):
            ref = response((7,coeff))
            out.extend(compare(ref,response((h,coeff))) for h in range(8,14))
        return torch.stack(out,1)


def run(model,src,rows,off,templates,batch,ordinary,pilot):
    # Ordinary grid and the substitution grid both use unedited prefixes.
    plans_ = plans(ordinary)
    ix = {tuple(q):i for i,q in enumerate(templates)}
    v = src[16,1,:,1,3]
    chunks = []
    for start in range(0,len(rows),batch):
        group = rows[start:start+batch]
        ids = np.array([ix[n,b] for n,b,*_ in group])
        if ordinary:
            diff = model.bank.constant[16,1,1,3]-v[ids]
        else:
            diff = v[[ix[n,d] for n,b,d in group]]-v[ids]
        model.prepare(src[:,:,ids],diff)
        records = [model.generate(rule) for rule in plans_.values()]
        saved = {"diff":diff}
        for k,values in zip(("ids","gap","profile"),zip(*records,strict=True),strict=True):
            y = torch.stack(values,1).cpu().numpy()
            saved[k] = y.astype("i4") if k=="ids" else y
        if not ordinary:
            saved["effects"] = model.effects().cpu().numpy()
        saved["reconstruction"] = torch.stack(model.reconstruction).amax(0).cpu().numpy()[None]
        chunks.append(saved)
        print("common",off,"ordinary" if ordinary else "swap",start+len(group),len(rows),time.ctime(),
              torch.cuda.max_memory_reserved()/2**30,flush=True)
        if pilot:
            break
    return {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+",choices=list(PROMPTS))
    p.add_argument("--weights",type=Path,default=default_weights())
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--batch",type=int,default=320)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--pilot-dir",type=Path,default=None)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    m = Full(a.weights)
    temp = test()
    for tag in a.runs:
        m.set_prefix(PROMPTS[tag])
        bank = Bank(m)
        sim = Compare(m,a.device,bank)
        cache = prefix(m,[f"{n}*{b}" for n,b in temp])
        meta = dict(tag=tag, prefix=PROMPTS[tag], sha256=DIGEST, revision=REV, torch=str(torch.__version__),
                    numpy=np.__version__,device=a.device,batch=a.batch,source=digest(cache),
                    mean=digest(bank.constant),right=digest(bank.right),
                    swap=list(plans(False)),ordinary=list(plans(True)),stages=STAGES,effects=EFFECTS,
                    rows=grid(),questions=temp)
        out = dict(meta=json.dumps(meta),a=sim.a,b=sim.b)
        for ordinary,name,inputs in ((True,"ordinary",temp),(False,"swap",grid())):
            record = run(sim,cache,inputs,tag,temp,a.batch,ordinary,a.pilot)
            out.update({name+"_"+k:v for k,v in record.items()})
        del sim
        if a.pilot and a.pilot_dir is None:
            continue
        path = (a.pilot_dir if a.pilot else DATA)/f"common_{tag}.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,**out)
        tmp.replace(path)


if __name__=="__main__":
    main()
