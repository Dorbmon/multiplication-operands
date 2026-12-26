"""Specialize the gated delta calculation to one uncached chunk starting at zero.

For short prompts the entire history fits in one chunk. With no previous
state, the within-chunk triangular solve for the values is enough. Only
the omitted old-state terms would use the second triangular solve (for
the keys). No subsequent chunk reads a returned matrix. The ordinary
library recurrence remains the reference for validation.
"""
import hashlib
import os
from pathlib import Path
import sys

import torch
from torch.nn.functional import pad


def direct(q,k,v,g,beta):
    """Normalize query/key inputs. Output B x T x H_v x D_v (in input dtype)."""
    length = q.shape[1]
    m = 32 if length <= 32 else 64
    assert 0 < length <= m and q.shape==k.shape and q.dtype==k.dtype==v.dtype==torch.bfloat16
    copies,rem = divmod(v.shape[-2],k.shape[-2])
    assert copies>0 and not rem and g.shape==beta.shape==v.shape[:-1]

    def heads(x):
        return x.transpose(1,2).float().contiguous()

    def scaled(x):
        t = heads(x)
        if copies>1:
            t = t.repeat_interleave(copies,dim=1)
        return t*torch.rsqrt((t*t).sum(-1,keepdim=True)+1e-6)

    def width(x):
        return pad(x,(0,0,0,m-length))

    # Decay from position j to position i, zero outside the causal triangle.
    log = pad(heads(g),(0,m-length)).cumsum(-1)
    future = torch.ones((m,m),dtype=torch.bool,device=q.device).triu(1)
    decay = (log.unsqueeze(-1)-log.unsqueeze(-2)).masked_fill(future,-torch.inf).exp()
    rate = pad(heads(beta),(0,m-length)).unsqueeze(-1)
    key = width(scaled(k))
    rhs = rate*width(heads(v))
    # Solve (I + strict_lower(A)) U = diag(beta) V for the within-chunk writes.
    a = ((key*rate)@key.mT)*decay
    u = torch.linalg.solve_triangular(a,rhs,upper=False,unitriangular=True)
    score = (width(scaled(q)*q.shape[-1]**-.5)@key.mT)*decay
    return (score@u)[:,:,:length].transpose(1,2).to(q.dtype)


class Checked:
    def __init__(self,native,verify_all=False):
        self.native = native
        self.verify_all = verify_all
        self.seen = set()
        self.calls = self.compared = self.elements = 0

    def __call__(self,q,k,v,*args,**kwargs):
        assert not args and kwargs.get("initial_state") is None
        assert not kwargs.get("output_final_state") and kwargs["use_qk_l2norm_in_kernel"]
        assert kwargs.get("cu_seqlens") is None and kwargs.get("chunk_size",64)==64
        shape = (tuple(q.shape),tuple(v.shape))
        check = self.verify_all or shape not in self.seen or self.calls<24 or self.calls%1024==0
        self.calls += 1
        self.seen.add(shape)
        if check:
            ref,state = self.native(q,k,v,*args,**kwargs)
            assert state is None
        out = direct(q,k,v,kwargs["g"],kwargs["beta"])
        if check:
            assert torch.equal(out,ref) and torch.isfinite(out).all(), (shape,self.calls,int((out!=ref).sum()))
            self.compared += 1
            self.elements += out.numel()
        return out,None


def module(s):
    assert s.key=="q35b"
    return sys.modules[type(s.layers[0].linear_attn).__module__]


def followup_model(key):
    """Use the reference loader for all models. Only 9B secondary runs opt in."""
    from runtime import Model
    s = Model(key)
    install(s)
    return s


def install(s):
    if s.key!="q35b" or os.environ.get("Q35B_REFERENCE"):
        return
    m = module(s)
    assert not isinstance(m.torch_chunk_gated_delta_rule,Checked)
    m.torch_chunk_gated_delta_rule = Checked(m.torch_chunk_gated_delta_rule)
    if os.getenv("TRIAL_CACHE"):
        tag = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        os.environ["TRIAL_CACHE"] = str(Path(os.environ["TRIAL_CACHE"])/("short_"+tag))


@torch.inference_mode()
def audit(s,bs=8):
    from unittest.mock import patch
    from free import Greedy
    from scoring import Scores,load,rank_heads
    from panel import sample
    from runtime import archive
    dev = Scores(load("q35b_dev"))
    selected = rank_heads(dev,Scores(load("q35b_heads")))
    greedy = Greedy(s,dev,selected)
    free = load("q35b_free")
    assert free["meta"]==s.meta()
    assert free["bs"]==bs and s.key=="q35b"
    model_module = module(s)
    checks = Checked(model_module.torch_chunk_gated_delta_rule,verify_all=True)
    cases = sample("test")
    result = []
    with patch.object(model_module,"torch_chunk_gated_delta_rule",checks):
        for i in [0,96,192]:
            part = cases[i:i+bs]
            ids = greedy.generate(part)
            assert ids=={k:v[i:i+bs] for k,v in free["ids"].items()}
            result.append(dict(start=i,ids=ids))
            print("Checked",i,checks.compared,checks.elements,flush=True)
    assert checks.compared==checks.calls==24*4*len(result)
    archive("q35b_short",dict(meta=s.meta(),bs=bs,results=result,
                calls=checks.calls,elements=checks.elements,shapes=sorted(checks.seen)))


if __name__=="__main__":
    from runtime import Model
    audit(Model("q35b"))
