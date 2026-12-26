"""Compare columns of the input embeddings and rows of the value projections on CPU."""
import json
from pathlib import Path
import numpy as np
from safetensors import safe_open
import torch

from bridge_plan import DATA, DIGIT, KEYS, source, digest
from runtime import path_for

LAYERS = list(range(3,32,4))


def norm(x):
    length = np.linalg.norm(x,axis=1,keepdims=True)
    assert np.all(length>0)
    return x/length


def vector(path):
    p = path/"model.safetensors.index.json"
    index = json.loads(p.read_text())["weight_map"]
    def read(k,keep=None):
        name = "model.language_model."+k+".weight"
        with safe_open(path/index[name],framework="pt",device="cpu") as s:
            x = s.get_tensor(name)
            if keep is not None:
                x = x.index_select(0,torch.tensor(keep))
            assert x.dtype==torch.bfloat16
            return x.double().numpy()
    return read


def embeddings(key,ids):
    x = vector(path_for(key))("embed_tokens",ids).T
    assert x.shape==((2560 if key=="q35m" else 4096),1280)
    return x-x[:,:1024].mean(1,keepdims=True)


def projection(key,i):
    m = vector(path_for(key))(f"layers.{i}.self_attn.v_proj")
    assert m.shape==(1024,2560 if key=="q35m" else 4096)
    return m


def profiles(w):
    # Map a row to its cosines to rows in the three *other* groups.
    u = np.stack([norm(v) for v in w])
    c = u@u.transpose(0,2,1)
    assert np.max(abs(c.diagonal(axis1=1,axis2=2)-1))<1e-12
    group = np.arange(1024)//256
    return np.stack([np.stack([norm(m[group==h][:,group!=h]) for h in range(4)]) for m in c])


def rotation_test(left,right,result):
    a,b = profiles(left),profiles(right)
    rng = np.random.default_rng(1388)
    order = np.concatenate([rng.permutation(256)+256*i for i in range(3)])
    for k,w in [("profile",a),("shuffle",a[:,:,:,order])]:
        sim = w[:,None]@b.transpose(0,1,3,2)[None]
        best = sim.argmax(-1)
        result[k+"_best"] = best.astype("i2")
        result[k+"_values"] = np.stack([sim.diagonal(axis1=-2,axis2=-1),sim.max(-1)],axis=-1)
        print(k,(best==np.arange(256)).sum((2,3)),flush=True)


def main():
    torch.set_num_threads(3)
    info = [source(k)[2] for k in KEYS]
    assert info[0]["alphabet"]==info[1]["alphabet"]
    assert all([i for i,t in enumerate(z["meta"]["layers"]) if t=="full_attention"]==LAYERS for z in info)
    ids = [i for w,i in info[0]["alphabet"]]
    a,b = [embeddings(k,ids) for k in KEYS]
    query = norm(a[:,:1024])
    matched = {}
    held = norm(a[:,1024:])@norm(b[:,1024:]).T
    train = query@norm(b[:,:1024]).T
    shuffled = query[:,np.random.default_rng(87102).permutation(1024)]@norm(b[:,:1024]).T
    result = dict(layers=LAYERS,ids=ids,checkpoints={k:list(DIGIT[k]) for k in KEYS},
                  digests={k:digest(k) for k in KEYS})
    for k,sim in [("aligned",train),("permuted",shuffled),("identity",train)]:
        j = np.arange(len(query))
        match = sim.argmax(1) if k!="identity" else j
        matched[k] = match
        back = sim.argmax(0)
        result[k+"_index"] = match
        result[k+"_back"] = back
        result[k+"_scores"] = np.stack([sim[j,match],train[j,match],held[j,match]],axis=-1)
        print(k,"distinct",len(set(match)),"mutual",int((back[match]==j).sum()),
              "increasing",int((np.diff(match)>0).sum()),"cosine",result[k+"_scores"].mean(0),flush=True)
    del train,held,shuffled
    left = np.stack([norm(projection(KEYS[0],i)) for i in LAYERS])
    right = np.stack([projection(KEYS[1],i) for i in LAYERS])
    for k,match in matched.items():
        # For each larger-model layer compare against all layers of the 4B.
        sims,best = [],[]
        for l,t in enumerate(right):
            r = norm(t[:,match])
            c = (left.reshape(-1,left.shape[-1])@r.T).reshape(len(LAYERS),1024,1024)
            if k=="aligned":
                print("9B",LAYERS[l],"corresponding",np.round(c.diagonal(axis1=1,axis2=2).mean(1),3),
                      "nearest",(c.argmax(2)==np.arange(1024)).sum(1),flush=True)
            choice = c.argmax(2)
            best.append(choice.astype("i2"))
            sims.append(np.stack([c.diagonal(axis1=1,axis2=2),c.max(2)],axis=-1))
        result[k+"_best"] = np.swapaxes(best,0,1)
        result[k+"_values"] = np.swapaxes(sims,0,1)
    rotation_test(left,right,result)
    path = DATA/"axes.npz"
    tmp = path.with_suffix(".part.npz")
    packed = {k:v for k,v in result.items() if isinstance(v,np.ndarray)}
    meta = {k:v for k,v in result.items() if k not in packed}
    np.savez_compressed(tmp,metadata=json.dumps(meta),**packed)
    tmp.replace(path)


if __name__=="__main__":
    main()
