"""Optional full-prompt Transformers replay of the scalar and final-block interventions."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from settings import DATA
from upper_cpu import default_weights, DIGEST, REV


def run(model, tokenizer, tag, batch):
    with np.load(DATA/f"envelope_{tag}.npz") as a, np.load(DATA/f"lastpaths_{tag}.npz") as b:
        meta = json.loads(a["meta"].item())
        assert json.loads(b["meta"].item())==meta
        assert meta["tag"]==tag and meta["revision"]==REV and meta["sha256"]==DIGEST
        first,old,top,gaps = a["first"],a["values"],b["top"][:,:,:,0],b["gap"]
    dev,questions = meta["dev"],meta["questions"]
    rows = dev+questions
    prompts = [meta["prefix"]+f"{n}*{b}=" for n,b in rows]
    ids = tokenizer(prompts,return_tensors="pt",add_special_tokens=False).input_ids.to(model.device)
    assert len(ids)==608 and len(dev)==210 and len(questions)==398
    down = model.model.layers[22].mlp.down_proj
    attention = model.model.layers[23].self_attn
    mlp = model.model.layers[23].mlp
    def predict(q):
        return model(input_ids=q,use_cache=False,logits_to_keep=1).logits[:,-1].topk(2,dim=-1)
    def listen(stack,module,fn,before=False):
        hook = module.register_forward_pre_hook(fn) if before else module.register_forward_hook(fn)
        stack.callback(hook.remove)
    # Capture ordinary responses at the last query via native module calls.
    xs,att,writes,lead,second = [],[],[],[],[]
    for q in ids.split(batch):
        one = predict(q).indices[:,0]
        lead.append(one)
        with ExitStack() as hooks:
            listen(hooks,down,lambda _,x:xs.append(x[0][:,-1,3533].clone()),True)
            listen(hooks,attention,lambda _,x,y:att.append(y[0][:,-1].clone()))
            listen(hooks,mlp,lambda _,x,y:writes.append(y[:,-1].clone()))
            second.append(predict(torch.cat([q,one[:,None]],1)).indices[:,0])
    lead,second,z,aa,mm = map(torch.cat,(lead,second,xs,att,writes))
    actual = torch.stack([lead,second],1).cpu().numpy()
    assert np.array_equal(actual,first)
    change = float(np.max(abs(z.cpu().numpy()-old)))
    assert change<0.01
    ids = torch.cat([ids,lead[:,None]],1)
    # Union of a complete row, a full column and a seeded source per test question.
    pairs = {(questions.index([44,4]),k) for k in range(len(rows))}
    pairs.update((i,dev.index([51,6])) for i in range(len(questions)))
    rng = np.random.default_rng(43913)
    pairs.update((i,int(rng.integers(len(rows)))) for i in range(len(questions)))
    rg = np.array(sorted(pairs))
    results = []
    for arm in range(5):
        winners = []
        margins = []
        for start in range(0,len(rg),batch):
            src,dst = torch.as_tensor(rg[start:start+batch],device=model.device).T
            src = src+len(dev)
            delta = []
            def replace(_,x):
                u,=x
                u = u.clone()
                u[:,-1,3533] = z[dst]
                return (u,)
            def adjust(_,x,y):
                out = y[0].clone()
                if arm==3:
                    delta.append(aa[src]-out[:,-1])
                if arm in (0,2):
                    out[:,-1] = aa[src]
                return (out,*y[1:])
            def restore(_,x,y):
                out = y.clone()
                if arm in (0,1):
                    out[:,-1] = mm[src]
                elif arm==3:
                    # Undo the attention change on the skip after M23 sees it.
                    out[:,-1] += delta.pop()
                return out
            with ExitStack() as hooks:
                listen(hooks,down,replace,True)
                listen(hooks,attention,adjust)
                listen(hooks,mlp,restore)
                scores,chosen = predict(ids[src])
                winners.append(chosen[:,0])
                margins.append(scores[:,0]-scores[:,1])
        i,j = rg.T
        miss = torch.cat(winners).cpu().numpy()!=top[i,j,arm]
        gap = gaps[i,j,arm]
        err = np.abs(torch.cat(margins).cpu().numpy()-gap)
        row = dict(arm=arm,n=len(i),different=int(miss.sum()),max_margin_error=float(err.max()),
                   max_gap_at_change=float(gap[miss].max(initial=0)))
        print(tag,row,flush=True)
        assert err.max()<0.01 and not (miss & (gap>0.01)).any()
        results.append(row)
    return dict(tag=tag,ordinary=len(first),max_activation_error=change,results=results)


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,default=default_weights())
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    parser.add_argument("--batch",type=int,default=96)
    args=parser.parse_args()
    if not __debug__:
        raise SystemExit("Use Python with assertions enabled.")
    with args.weights.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==DIGEST
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    root=args.weights.parent
    tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,dtype=torch.float32,
                                            attn_implementation="eager").to(args.device).eval()
    result=[run(model,tokenizer,tag,args.batch) for tag in ("original","new")]
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
