"""Common short arithmetic prompt for direct, frozen text inference across series."""
from pathlib import Path
import json, gzip, os, sys
import torch
import transformers
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM,AutoConfig
from contextlib import contextmanager
torch.set_num_threads(6)
HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
from checkpoints import MODELS,PREFIX
def path_for(key):
    name,revision=MODELS[key]
    return Path(os.environ.get('MODEL_'+key.upper(),Path.home()/'.cache'/'huggingface'/'hub'/('models--'+name.replace('/','--'))/'snapshots'/revision))

def archive(name,obj):
    path=DATA/(name+'.json.gz')
    tmp=path.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    tmp.replace(path)
def read(name):
    return json.load(gzip.open(DATA/(name+'.json.gz')))

class Format:
    def __init__(self,key):
        self.key=key
        self.path=path_for(key)
        folder=self.path/'tokenizer-compat' if key=='q4' else self.path
        self.t=Tokenizer.from_file(str(folder/'tokenizer.json'))
        self.prefix=PREFIX
        self.digits=self.encode('0123456789')
        self.nl=self.encode('\n')
        self.text=PREFIX+'37*9=333'
        print(key,self.digits,self.nl,self.encode(self.text),flush=True)
        assert len(set(self.digits))==len(self.digits)==10 and len(self.nl)==1
        self.bos=[2] if key=="g4" else []
        self.r=len(self.encode(PREFIX+'37*'))
        assert self.encode(self.text)[self.r:]==[self.digits[9]]+self.encode('=')+[self.digits[3]]*3
        self.r+=len(self.bos)
        self.e=self.r+1
    def encode(self,s):return self.t.encode(s,add_special_tokens=False).ids
    def batch(self,facts,goals=None):
        rows=[]
        for j,(n,b) in enumerate(facts):
            base=self.encode(f'{self.prefix}{n}*{b}=')
            a='' if goals is None else str(goals[j])
            x=self.encode(f'{self.prefix}{n}*{b}={a}')
            assert x==base+[self.digits[int(t)] for t in a]
            assert base[-2]==self.digits[b]
            rows.append(self.bos+x)
        return torch.tensor(rows,dtype=torch.long,device='cuda')
    def targets(self,values):
        return torch.tensor([[self.digits[int(v)] for v in str(n)]+self.nl for n in values],device='cuda')

class Model(Format):
    def __init__(self,key):
        super().__init__(key)
        config=AutoConfig.from_pretrained(self.path,local_files_only=True)
        self.c=config.get_text_config()
        if key=='q4' and not os.getenv('Q4_VENDOR'):
            from fixed_groups import enable
            enable()
        if key in ('g4','q4'):
            from mapped import mapped_text
            self.m=mapped_text(self.path,self.c)
        else:
            self.m,loading=AutoModelForCausalLM.from_pretrained(self.path,config=self.c,dtype=torch.bfloat16,
                        local_files_only=True,attn_implementation='sdpa',output_loading_info=True)
            print({k:(len(v),list(v)[:1]) for k,v in loading.items() if v},flush=True)
            assert not loading.get('missing_keys') and not loading.get('mismatched_keys')
        self.m.eval().requires_grad_(False)
        self.layers=self.m.model.layers
        if key in ('g4','q35b','q4') or (key=='q35m' and 'RESIDENT_LAYERS' in os.environ):
            self.stream(int(os.environ.get('RESIDENT_LAYERS', '0' if key=='q4' else '12')))
        else:self.m.to('cuda')
        print(self.m.__class__.__name__,len(self.layers),torch.cuda.memory_allocated()/2**30,flush=True)
    def stream(self,resident):
        # Keep the large matrices on the host and stage one layer at a
        # time. References to the host tensors survive each GPU transfer.
        self.m.lm_head.to('cuda')
        for name,child in self.m.model.named_children():
            if name!='layers':child.to('cuda')
        self.restore=[]
        def stage(mod,inputs):
            for parameter,host in self.restore:parameter.data=host
            self.restore=[]
            for name,parameter in mod.named_parameters():
                if 'ngram_embedding' in name:continue
                self.restore.append((parameter,parameter.data))
                parameter.data=parameter.detach().to('cuda')
        for i,layer in enumerate(self.layers):
            if i<resident:layer.to('cuda')
            else:
                for b in layer.buffers():b.data=b.to('cuda')
                layer.register_forward_pre_hook(stage)

    def meta(self):
        name,sha=MODELS[self.key]
        return dict(name=name,revision=sha,torch=torch.__version__,transformers=transformers.__version__,
                    device=torch.cuda.get_device_name(),dtype='bfloat16',**({'experts':'vendor' if os.getenv('Q4_VENDOR') else 'fixed_groups'} if self.key=='q4' else {}),attention=self.c._attn_implementation,
                    layers=self.c.layer_types,heads=self.c.num_attention_heads,digits=self.digits,nl=self.nl,prefix=self.prefix,bos=self.bos)

@torch.inference_mode()
def test(key):
    if key=='formats':
        for k in MODELS: Format(k)
        return
    model=Model(key)
    facts=[(34,6),(34,3),(37,9),(37,4),(68,3),(97,8)]
    x=model.batch(facts)
    expected=model.batch(facts,[n*b for n,b in facts])
    scores=model.m(expected,use_cache=False,logits_to_keep=4).logits
    print('forced',scores.argmax(-1).tolist())
    for j in range(5):
        step=model.m(x,use_cache=False,logits_to_keep=1).logits[:,-1].argmax(-1)
        x=torch.cat([x,step[:,None]],1)
    print('greedy',[model.t.decode(y) for y in x[:,model.e+1:].tolist()])

if __name__=='__main__':test(sys.argv[1])
