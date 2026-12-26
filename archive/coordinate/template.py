"""Replace M22 channel 3533 by a function of E and the generated first digit."""
import gzip,json,time
import numpy as np
import torch
from short import (Model,Batch,metadata,archive,chunks,DATA,NEW,FRESH,TRAIN,Local,neuron,
                   Fit,DIM,decode,codebook,centers,compress,gpu)
from receiver_plan import rows
from intervene import rotate_half
from template_plan import HEADS,predict,compact,choices,interventions

def prepare(s,examples,idx):
    b=Batch(s,examples)
    b.run(steps=1)
    b.i=1
    e=b.r+1
    ce,se=s.m.model.rotary_emb(b.suffix.bfloat16(),torch.tensor([[e]],device='cuda'))
    # rotary_emb takes the dtype from the reference tensor.
    layer=s.layers[22]
    atten=layer.self_attn
    w=torch.stack([m.weight[idx].float()for m in (layer.mlp.up_proj,layer.mlp.gate_proj)],1)
    w=w*layer.post_attention_layernorm.weight[:,None].float()
    proj=(atten.o_proj.weight.float().T@w).view(14,64,2)
    which=list(HEADS)
    other=[h for h in range(14)if h not in which]
    p=proj[which]
    result=[]
    for d in range(1,10):
        b.past.crop(e+1)
        z={}
        scratch={}
        def config(t,add):
            def entry(m,args,kw):scratch['pos']=kw['position_embeddings']
            def record(m,args,out):
                c,u=scratch['pos']
                x=out.view(len(examples),1,14,64).transpose(1,2)[:,which,0]
                q=(x*c+rotate_half(x)*u).float()*atten.scaling
                scratch['q']=q
                z['query']=q*ce.float()-rotate_half(q)*se.float()
            def initial(m,args):
                scratch['skip']=args[0][:,0].float()@w
            def collect(t,weight,all_heads,cache):
                k=cache.keys[:,0].float()
                v=cache.values[:,0].float()
                logits=scratch['q']@k.transpose(1,2)
                assert torch.allclose(logits.softmax(-1),weight[:,which],atol=2e-5)
                chosen=logits[:,:,e].clone()
                logits[:,:,e]=-torch.inf
                z['others']=logits.logsumexp(-1)
                alt=logits.softmax(-1)@v
                z['competing']=torch.einsum('bhd,hdt->bht',alt,p)
                outside=torch.einsum('bhd,hdt->bt',all_heads[:,other].float(),proj[other])
                z['offset']=scratch['skip']+outside+z['competing'].sum(1)
                score=(chosen-z['others']).sigmoid()
                desired=torch.einsum('bd,hdt->bht',v[:,e],p)
                scratch['reconstructed']=z['offset']+(score[:,:,None]*(desired-z['competing'])).sum(1)
            def scale(m,args):
                h=args[0][:,0].float()
                z['scale']=(h.square().mean(1)+m.variance_epsilon).rsqrt()
            def scalar(m,args):
                up,g=(scratch['reconstructed']*z['scale'][:,None]).T
                predicted=up*torch.nn.functional.silu(g)
                z['z']=args[0][:,0,idx].float()
                z['error']=predicted-z['z']
            add(atten,entry,pre=True,with_kwargs=True)
            add(atten.q_proj,record)
            add(layer.input_layernorm,initial,pre=True)
            t.value_edge(add,None,layer=22,collect=collect)
            add(layer.post_attention_layernorm,scale,pre=True)
            add(layer.mlp.down_proj,scalar,pre=True)
        b.step(torch.full((len(examples),1),d+15,device='cuda'),config)
        result.append(z)
    return p.cpu().numpy(),{k:torch.stack([v[k]for v in result],1).cpu().numpy()for k in result[0]}

def learn(s,raw,idx):
    parts=[prepare(s,ps,idx)for ps in chunks(TRAIN,100)]
    info={k:np.concatenate([o[k]for _,o in parts]).astype(float)for k in parts[0][1]}
    assert all(np.array_equal(p,parts[0][0])for p,_ in parts)
    Z,E=(info.pop(k)for k in ('z','error'))
    bank={k:v.mean(0).tolist()for k,v in info.items()}
    bank['projection']=parts[0][0].tolist()
    bank['mean']=compact(raw).astype(float).mean(0).tolist()
    return bank,dict(z=Z.tolist(),error=E.tolist())

def summarize(s,local,idx,bank,alphabet,mode):
    state=compact(local.old)
    r=neuron(s,local.source,idx,local.code)
    digit=np.array(r['ids'])[:,0]-15
    assert ((digit>=1)&(digit<=9)).all()
    values=r['z'].cpu().numpy()
    o=dict(old=state.tolist(),reference=values.tolist(),ids=dict(baseline=r['ids']),logits=dict(baseline=r['logits']))
    if mode=='native':
        candidates=choices(bank,state,digit)
        for name,h in [('correct',np.array(local.rows).prod(1)//100)]:
            candidates[name]=predict(bank,state,h)
    else:
        local.chars=alphabet
        local.coef=local.amplitude(local.old+local.graph_shift()-local.mu)[:,0]
        states={k:compact(local.old+local.change(k))for k in ('four','full','mean','reverse')}
        o['states']={k:v.tolist()for k,v in states.items()}
        candidates=interventions(bank,state,digit,states,values)
    o['candidates']={k:v.tolist()for k,v in candidates.items()}
    for key,y in candidates.items():
        out=neuron(s,local.source,idx,local.code,value=gpu(y))
        assert out['z'].tolist()==r['z'].tolist()
        o['ids'][key]=out['ids']
        o['logits'][key]=out['logits']
    return o

@torch.inference_mode()
def main():
    s=Model()
    book=codebook(s)
    original=json.load(gzip.open(DATA/'original.json.gz'))
    short=json.load(gzip.open(DATA/'short.json.gz'))
    idx=short['first']
    assert idx==3533
    raw=decode(original['training'],215,DIM)
    bank,diag=learn(s,raw,idx)
    print('template mean absolute formula error',np.abs(diag['error']).mean(),flush=True)
    fit=Fit(TRAIN,raw)
    alpha=centers(raw)
    result=dict(meta=metadata(),bs=100,idx=idx,train=TRAIN,bank=bank,observed=diag,panels={})
    for label,prompt in [('original',None),('new',NEW),('fresh',FRESH)]:
        if prompt:
            del s
            s=Model(prompt)
        for mode in ('native','test'):
            k=label+'_'+mode
            part=result['panels'][k]=dict(prefix=s.prefix,rows=rows(mode),groups=[])
            for i,ps in enumerate(chunks(part['rows'],100)):
                local=Local(s,fit,ps,book,original['edges'])
                g=summarize(s,local,idx,bank,alpha,mode)
                ref=short['results'][k]['groups'][i]['ids']['right'if mode=='test'else'base']
                assert g['ids']['baseline']==ref
                part['groups'].append(g)
                del local
                print(k,i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(DATA/'template.json.gz',result)
if __name__=='__main__':main()
