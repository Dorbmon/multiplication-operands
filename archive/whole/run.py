"""Matched one- and two-variable tests across tokenizer families."""
import time,json,gzip,os,sys
import torch
import transformers
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
from scheme import MODELS,ROOT,Local,head_search,selection,load,scan,sample,rectangles,equals
from interchange import perform,Sweep,hooks
from checkpoints import PREFIX
from free import Greedy
from combine import Factorial

def archive(key,stage,t):
    path=ROOT/'data'/f'{key}_{stage}.json.gz'
    tmp=path.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(t,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    tmp.replace(path)

class Model:
    def __init__(self,key):
        self.key=key
        name,rev,self.left_width=MODELS[key]
        self.answer_steps=4 if self.left_width==2 else 2
        path=os.getenv('MODEL_'+key.upper(),str(ROOT.home()/'.cache/huggingface/hub'/('models--'+name.replace('/','--'))/'snapshots'/rev))
        self.t=Tokenizer.from_file(path+'/tokenizer.json')
        self.e=len(self.encode(PREFIX+'37*9'))
        self.r=self.e-1
        self.nl=self.encode('\n')
        self.answers=[self.encode(str(i))for i in range(100,1000)]
        assert len({tuple(t)for t in self.answers})==900 and len(self.nl)==1
        assert all(len(x)+1==self.answer_steps for x in self.answers)
        assert all(len(self.encode(str(x)))==self.left_width for x in range(10,100))
        self.m,info=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                               output_loading_info=True,attn_implementation='sdpa')
        assert not info.get('missing_keys') and not info.get('mismatched_keys')
        self.m.eval().requires_grad_(False).cuda()
        self.layers=self.m.model.layers
        self.c=self.m.config
        self.info=dict(name=name,revision=rev,left_width=self.left_width,steps=self.answer_steps,
          prefix=PREFIX,answers=self.answers,nl=self.nl,layers=['full_attention']*len(self.layers),
          heads=self.c.num_attention_heads,torch=torch.__version__,transformers=transformers.__version__,
          device=torch.cuda.get_device_name(),dtype='bfloat16',attention=self.c._attn_implementation)
        print(key,name,len(self.layers),self.left_width,self.answer_steps,self.encode(PREFIX+'37*9=333\n'),flush=True)
        if self.c.model_type=='granite':
            self.info.update({k:getattr(self.c,k) for k in
                ['embedding_multiplier','residual_multiplier','logits_scaling','attention_multiplier']})
            # Check the complete vocabulary at the number and newline queries.
            batch=self.batch([(37,9),(68,3),(42,8)],[333,204,336])
            native=self.m(batch,use_cache=False,logits_to_keep=2).logits
            h=self.m.model(batch,use_cache=False).last_hidden_state[:,-2:].contiguous()
            score=Numbers(self,{}).logits(h)
            assert torch.equal(native,score)
            self.info.update(verified_logits=score.numel())
    def meta(self):return self.info
    def encode(self,v):return self.t.encode(v,add_special_tokens=False).ids
    def batch(self,facts,goals=None):
        rows=[]
        for j,(n,b) in enumerate(facts):
            text=PREFIX+f'{n}*{b}='
            base=self.encode(text)
            assert len(base)==self.e+1
            assert base[self.r-1-self.left_width:]==self.encode(str(n))+self.encode('*')+self.encode(str(b))+self.encode('=')
            if goals is not None:
                goal=goals[j]
                assert self.encode(text+str(goal)+'\n')==base+self.answers[goal-100]+self.nl
                base=base+self.answers[goal-100]
            rows.append(base)
        return torch.tensor(rows,device='cuda')

class Scaled(Sweep):
    def logits(self,h):
        z=super().logits(h)
        if getattr(self.s.c,'model_type',None)=='granite':
            z=z/self.s.c.logits_scaling
        return z

class Numbers(Scaled):
    def run(self,ps,extra=None):
        self.y=torch.tensor([[self.s.answers[n*b-100][0],self.s.answers[n*d-100][0]] for n,b,d in ps],device='cuda')
        return super().run(ps,extra)
    def score(self,h):
        z=self.logits(h.contiguous())
        return z.argmax(-1).tolist(),torch.gather(z[:,0],1,self.y).float().tolist()

class Equal:
    def __init__(self,s,i,choice):
        self.s=s
        self.att=s.layers[i].self_attn
        self.rest=choice['order'][2:]
        self.labels=['clean','target','source','control','sham','direct','same_product','pair','same_right','ref']
    def group(self,x):return x.unflatten(0,(len(self.labels),self.n))
    def values(self,m,args,h):
        y=self.group(h.clone())
        y[4:9,:,self.s.r]=y[[0,1,2,2,3],:,self.s.r]
        return y.flatten(0,1)
    def output(self,m,args):
        y=self.group(args[0].clone()).unflatten(-1,(-1,self.att.head_dim))
        y[4:9,:,:self.s.e]=y[0,:,:self.s.e]
        y[7,:,self.s.e:,self.rest]=y[9,:,self.s.e:,self.rest]
        return (y.flatten(-2).flatten(0,1),)
    def generate(self,rows):
        s=self.s
        self.n=len(rows)
        raw=[s.batch(v)for v in zip(*[[(n,b),(n,d),(m,d),(m,b)]for n,b,d,m in rows])]
        x=raw[0].repeat(len(self.labels),1)
        self.group(x)[:4]=torch.stack(raw)
        with hooks() as add:
            add(self.att.v_proj,self.values)
            add(self.att.o_proj,self.output,pre=True)
            for j in range(s.answer_steps):
                t=self.group(s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1].argmax(-1))
                t[9]=t[7]
                x=torch.cat([x,t.flatten()[:,None]],1)
        ids=self.group(x)[:,:,s.e+1:]
        assert torch.equal(ids[0],ids[4])
        return {k:ids[j].tolist()for j,k in enumerate(self.labels[:-1])}

@torch.inference_mode()
def main(key,bs,stages):
    s=Model(key)
    for stage in stages:
        print('stage',stage,time.ctime(),flush=True)
        if stage!='dev':dev=Local(load(key,'dev'))
        if stage in ('dev','heads'):
            pl=scan(len(s.layers))if stage=='dev'else head_search(dev)
            obj=perform(s,sample('dev'),pl,bs=18,engine=Numbers)
            obj.update(bs=18)
            f=Local(obj)
            print(f.ok.sum(),f.select() if stage=='dev'else selection(dev,f))
        else:
            selected=selection(dev,Local(load(key,'heads')))
            i=dev.select()['edge']
            if stage=='free':
                rows=sample('test')
                trial=Greedy(s,dev,selected)
                apply=lambda x:trial.generate(x,steps=s.answer_steps)
            elif stage=='combine':
                rows=rectangles()
                apply=Factorial(s,i,selected[i]).generate
            else:
                assert stage=='equal'
                rows=equals()
                apply=Equal(s,i,selected[i]).generate
            obj=dict(meta=s.meta(),stage=stage,site=i,choice=selected[i],split=dev.select()['split'],cases=rows,ids={},bs=bs)
            for j in range(0,len(rows),bs):
                vals=apply(rows[j:j+bs])
                for k,y in vals.items():obj['ids'].setdefault(k,[]).extend(y)
                print(key,stage,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        archive(key,stage,obj)

if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3:])
