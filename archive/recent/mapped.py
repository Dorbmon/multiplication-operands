"""Memory-mapped text-only load for multimodal release checkpoints.

Bind each requested parameter by exact name and shape. The special N-gram
lookup is the same row concatenation as Transformers, indexed shard by shard
on the CPU to avoid allocating a second copy of the table.
"""
import json
from bisect import bisect_right
import torch
from torch import nn
from safetensors import safe_open
from transformers import AutoModelForCausalLM
from accelerate import init_empty_weights

class SplitLookup(nn.Module):
    def __init__(self,rows,shape):
        super().__init__()
        self.shards=rows
        self.edges=[0]
        for a in rows:
            assert a.shape[1]==shape[1] and a.dtype==rows[0].dtype
            self.edges.append(self.edges[-1]+len(a))
        assert self.edges[-1]==shape[0]
    @property
    def weight(self):
        # Used by the PLE layer solely to determine the lookup device.
        return self.shards[0]
    def forward(self,ids):
        ix=ids.cpu().flatten()
        assert ix.min()>=0 and ix.max()<self.edges[-1]
        result=self.weight.new_empty(len(ix),self.weight.shape[1])
        for lo,hi,matrix in zip(self.edges,self.edges[1:],self.shards):
            use=(ix>=lo)&(ix<hi)
            result[use]=matrix.index_select(0,ix[use]-lo)
        return result.view(*ids.shape,-1).to(ids.device)

def mapped_text(path,config,attn='sdpa'):
    index_file=path/'model.safetensors.index.json'
    if index_file.exists():index=json.loads(index_file.read_text())['weight_map']
    else:
        with safe_open(path/'model.safetensors','pt',device='cpu') as f:index={k:'model.safetensors' for k in f.keys()}
    with init_empty_weights(include_buffers=False):
        model=AutoModelForCausalLM.from_config(config,dtype=torch.bfloat16,attn_implementation=attn,**({'experts_implementation':'grouped_mm'} if config.model_type=='qwen4_moe_text' else {}))
    required=model.state_dict()
    handles={}
    def read(name):
        f=index[name]
        if f not in handles:handles[f]=safe_open(path/f,'pt',device='cpu')
        return handles[f].get_tensor(name)
    actual={}
    for key,empty in required.items():
        source=key.replace('model.','model.language_model.',1)
        if source not in index and key=='lm_head.weight' and config.tie_word_embeddings:
            source='model.language_model.embed_tokens.weight'
        if key.endswith('ngram_embedding.weight') and source not in index:
            name=key[:-len('.ngram_embedding.weight')]
            prefix=source[:-len('weight')]+'shard_'
            keys=sorted([k for k in index if k.startswith(prefix)],key=lambda k:int(k[len(prefix):].split('.')[0]))
            assert keys==[prefix+str(i)+'.weight' for i in range(len(keys))]
            model.get_submodule(name).ngram_embedding=SplitLookup([read(k) for k in keys],empty.shape)
            continue
        x=read(source)
        assert x.shape==empty.shape,(key,x.shape,empty.shape)
        if x.is_floating_point() and x.dtype!=empty.dtype:x=x.to(empty.dtype)
        actual[key]=x
    model.load_state_dict(actual,strict=True,assign=True)
    model.tie_weights()
    assert all(x.device.type=='cpu' for x in list(model.parameters())+list(model.buffers()))
    print('exact text keys',len(required),'loaded',len(actual),flush=True)
    return model
