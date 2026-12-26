"""A sparse conditional circuit for the hundreds digit, with a development-only search.

The circuit acts on a recipient's clean residuals. Inputs to predict() omit
the target facts and their activations. The only new signal is a shared
64-vector indexed by the requested multiplier. Downstream weights are frozen.
"""
import gzip
import itertools
import json
import math
import sys
import time
import torch
from engine import ROOT, Batch, Model, DEFAULT, archive, metadata
from paths import triple,references,dual
from circuit_test import codebook
from grid import chunks
from channels import class_scores

NODES=tuple(range(16,24))
HEADS=(7,8)
READ=24
NEW="87*3=261\n21*4=84\n58*6=348\n"
DATA=ROOT/'data'

def complete(mlps):
    sources=HEADS+tuple(mlps)
    return [(i,j) for j in tuple(mlps)+(READ,) for i in sources if i<j]

def bottleneck(x,sources):
    y=x.float()
    for source in sources:
        y=y+source
    return y.to(x.dtype)

class Conditional:
    def __init__(self,model,base,requested,book):
        self.model=model
        self.clean={}
        # Capture the operation of the actual unchanged network, then cache
        # its residuals. The source and target n*d are never run here.
        fields={}
        for start in range(0,len(base),240):
            c=base[start:start+240]
            b=Batch(model,c+c)
            def store(k,x):
                fields.setdefault(k,[]).append(x[:len(c)].clone())
            def read(batch,w,h,cache):
                store('v',cache.values[:,1,batch.r])
                store('alpha',w[:,7:9,batch.r])
            def capture(batch,add):
                batch.value_edge(add,None,collect=read)
                for i in NODES:
                    add(batch.layers[i].post_attention_layernorm,
                        lambda m,a,i=i:store(i,a[0][:,-1]),pre=True)
                add(batch.layers[-1],lambda m,a,h:store(READ,h[:,-1]))
            store('original',b.run(capture,steps=1)[:,0])
            del b
        self.clean={k:torch.cat(v) for k,v in fields.items()}
        z=book[[d-1 for d in requested],1].float()
        diff=z-self.clean['v'].float()
        self.contrast=diff
        self.W={h:model.layers[16].self_attn.o_proj.weight[:,h*64:(h+1)*64].float() for h in HEADS}
        self.zero={i:self.mlp(i,self.clean[i]).float() for i in NODES}
        self.norm=model.m.model.norm
        # Genuine greedy logits with all tokens, including invalid responses.
        assert torch.equal(self.readout(self.clean[READ]),self.clean['original'])

    def mlp(self,i,x):
        layer=self.model.layers[i]
        return layer.mlp(layer.post_attention_layernorm(x))

    def readout(self,x):
        return torch.cat([self.model.m.lm_head(self.norm(v)).argmax(-1) for v in x.split(512)])

    def predict(self,edges,channel_mask=None,save=None,contrast=None):
        delta={}
        dv=self.contrast if contrast is None else contrast
        for h in HEADS:
            delta[h]=(self.clean['alpha'][:,h-7,None]*dv)@self.W[h].T
        for j in NODES+(READ,):
            sources=[delta[i] for i,k in edges if k==j and i in delta]
            if not sources and j!=READ:continue
            x=bottleneck(self.clean[j],sources)
            if j==READ:return self.readout(x)
            if channel_mask is not None and j==20:
                layer=self.model.layers[j]
                def gated(v):
                    a=layer.post_attention_layernorm(v)
                    return layer.mlp.act_fn(layer.mlp.gate_proj(a))*layer.mlp.up_proj(a)
                applied=gated(x)
                native=gated(self.clean[j])
                gated_value=torch.where(channel_mask[None,:],applied,native)
                y=layer.mlp.down_proj(gated_value)
            else:y=self.mlp(j,x)
            delta[j]=y.float()-self.zero[j]
            if save is not None:save(j,x,delta[j])

def prepare(model,split,book):
    ps=triple(split)
    base=[(n,b) for n,b,_ in ps]
    requested=[d for _,_,d in ps]
    graph=Conditional(model,base,requested,book)
    baselines={'clean':[],'target':[],'edited':[]}
    for c in chunks(ps,240):
        target,_,batch=references(model,c)
        m=book[[d-1 for _,_,d in c]]
        baselines['target'].append(target)
        baselines['clean'].append(dual(batch,m,'clean'))
        baselines['edited'].append(dual(batch,m,'edited'))
        del batch
    clean,target,edited=[torch.cat(v) for v in baselines.values()]
    assert torch.equal(clean[:,0],graph.clean['original'])
    n,b,d=torch.tensor(ps,device='cuda').T
    good=(class_scores(clean)==n*b)&(class_scores(target)==n*d)
    changed=good&(n*b//100!=n*d//100)
    goal=n*d//100+15
    keep=changed&(edited[:,0]==goal)
    def score(y):
        return [int((changed&(y==goal)).sum()),int((keep&(y==goal)).sum())]
    output=dict(meta=metadata(),prefix=model.prefix,pairs=ps,clean=clean.tolist(),target=target.tolist(),
                edited=edited.tolist(),n=int(changed.sum()),reference=int(keep.sum()))
    return graph,score,output

def search(s,book):
    graph,score,out=prepare(s,'dev',book)
    threshold=math.ceil(.9*out['reference'])
    out['threshold']=threshold
    out['masks']=[]
    for size in range(9):
        for nodes in itertools.combinations(NODES,size):
            out['masks'].append([nodes,*score(graph.predict(complete(nodes)))])
        print('searched',size,len(out['masks']),time.ctime())
    qualified=[row for row in out['masks'] if row[2]>=threshold]
    if qualified:
        nodes,correct,retained=min(qualified,key=lambda row:(len(row[0]),-row[1],-row[2],row[0]))
    else:
        nodes,correct,retained=min(out['masks'],key=lambda row:(-row[2],-row[1],row[0]))
        threshold=retained
    print('initial',nodes,correct,retained,'threshold',threshold)
    edges=complete(nodes)
    out['nodes']=nodes
    out['removals']=[]
    while edges:
        candidates=[]
        for e in edges:
            trial=[a for a in edges if a!=e]
            candidates.append([e,*score(graph.predict(trial))])
        out['removals'].append(candidates)
        eligible=[row for row in candidates if row[2]>=threshold]
        if not eligible:break
        e,correct,retained=min(eligible,key=lambda row:(-row[1],-row[2],row[0]))
        edges.remove(e)
        print('prune',e,len(edges),correct,retained)
    out['edges']=edges
    out['first']=graph.predict(edges).tolist()
    print('final',edges,score(graph.predict(edges)))
    archive(DATA/'selection.json.gz',out)

def evaluate(s,book,label):
    with gzip.open(DATA/'selection.json.gz') as f:selection=json.load(f)
    graph,score,out=prepare(s,'test',book)
    edges=selection['edges']
    out['edges']=edges
    out['first']={}
    def record(key,es,**kw):
        y=graph.predict(es,**kw)
        out['first'][key]=y.tolist()
        print(key,score(y))
    record('none',[])
    record('only20',complete([20]))
    record('full',complete(NODES))
    record('dense',complete(selection['nodes']))
    record('graph',edges)
    record('zero',edges,contrast=torch.zeros_like(graph.contrast))
    assert out['first']['none']==out['first']['zero']
    for src,dest in edges:
        record(f'without_{src}_{dest}',[e for e in edges if e!=[src,dest]])
    for unit in HEADS+NODES:
        record(f'drop_{unit}',[e for e in edges if unit not in e])
    with gzip.open(DATA/'ranking.json.gz') as f:groups=json.load(f)['groups']
    for key,group in groups.items():
        mask=torch.zeros(4864,device='cuda',dtype=torch.bool)
        mask[group]=True
        record('keep_'+key,edges,channel_mask=mask)
        record('block_'+key,edges,channel_mask=~mask)
    archive(DATA/f'graph_{label}.json.gz',out)

@torch.inference_mode()
def run(mode):
    s=Model()
    book=codebook(s)
    if mode=='search':search(s,book)
    elif mode=='test':evaluate(s,book,'test')
    elif mode=='new':
        del s
        evaluate(Model(NEW),book,'new')
    else:raise ValueError(mode)

if __name__=='__main__':run(sys.argv[1])
