"""Generate a leading token from independently supplied digits and a frozen MLP stack.

There is no evaluation prompt in this forward pass. Only the input table indices
depend on the three input digits. The readout argmax includes the entire vocabulary.
"""
import sys
import itertools
import json
import gzip
import torch
from engine import Model, ROOT, Batch, metadata, archive, PAIR, ALL
from grid import GRID, DEV, DEMO

DATA=ROOT/'data'
DEV_GRID=[(n,b) for n,b in GRID if n//10 in DEV and n!=23]
TEST_GRID=[(n,b) for n,b in GRID if n//10 not in DEV and (n,b) not in DEMO]
LAYERS=tuple(range(16,24))
ROLES='TUR'
OFFSETS=[-3,-2,0]

def lookup(model, grid, prefix=None):
    """Use only a development set of left operands for contextual constants."""
    context=Batch(model,grid)
    rows={}
    def capture(b,add):
        def read(batch,weights,h,cache):
            pos=[b.r+x for x in OFFSETS]
            rows['alpha']=weights[:,:,pos].float()
            rows['v']=cache.values[:,:,pos].float()
        b.value_edge(add,None,collect=read)
        def save(k,x):rows[k]=x[:,-1].float()
        add(b.layers[16].post_attention_layernorm,lambda m,a:save('initial',a[0]),pre=True)
        for i in LAYERS:
            add(b.layers[i].self_attn.o_proj,lambda m,a,h,i=i:save('a'+str(i),h))
            add(b.layers[i].mlp,lambda m,a,h,i=i:save('m'+str(i),h))
            if i==20:
                add(b.layers[20].mlp.down_proj,lambda m,a:save('z',a[0]),pre=True)
    context.run(capture,steps=1)
    # Tens entries depend on a single digit after the fixed prefix.
    x=torch.tensor([model.template+[15+i] for i in range(10)],device='cuda')
    t=model.m.model(x,use_cache=True).past_key_values.layers[16].values[:,:,-1].float()
    n,b=torch.tensor(grid,device='cuda').T
    v=rows['v']
    u=torch.stack([v[n%10==i,:,1].mean(0) if (n%10==i).any() else v[:,:,1].mean(0) for i in range(10)])
    r=torch.stack([v[b==i,:,2].mean(0) if i else v[:,:,2].mean(0) for i in range(10)])
    const={k:v.mean(0) for k,v in rows.items()}
    table=torch.stack([t,u,r],dim=1)
    return const,table

class Detached:
    def __init__(self,model,grid=DEV_GRID):
        self.model=model
        self.const,self.table=lookup(model,grid)
        layer=model.layers[16]
        self.wo=layer.self_attn.o_proj.weight.float().view(896,14,64)
        self.group=torch.arange(14,device='cuda')//7
        # Map (digit, position, head) to one addition to the residual.
        self.value=(self.table-self.const['v'].transpose(0,1)[None]).index_select(2,self.group)
        self.per_head=torch.einsum('dphk,ohk,hp->dpho',self.value,self.wo,self.const['alpha'])

    def mlp(self,i,x,units=None):
        layer=self.model.layers[i]
        a=layer.post_attention_layernorm(x)
        if units is None:return layer.mlp(a)
        z=layer.mlp.act_fn(layer.mlp.gate_proj(a))*layer.mlp.up_proj(a)
        fixed=self.const['z'].to(z.dtype).expand_as(z).clone()
        fixed[:,units]=z[:,units]
        return layer.mlp.down_proj(fixed)

    def readout(self,x):
        return torch.cat([self.model.m.lm_head(self.model.m.model.norm(c)).argmax(-1) for c in x.split(512)])

    def compute(self,digits,heads=(ALL,ALL,PAIR),mlps=LAYERS,units=None,save=None):
        x=self.const['initial'].expand(len(digits),-1).clone()
        for j,hh in enumerate(heads):
            if not hh:continue
            x+=self.per_head[:,j,list(hh)].sum(1).index_select(0,digits[:,j])
        x=x.bfloat16()
        for i in LAYERS:
            if i!=16:x=x+self.const['a'+str(i)].bfloat16()
            y=self.mlp(i,x,units if i==20 else None) if i in mlps else self.const['m'+str(i)].bfloat16()
            x=x+y
            if save is not None:save(i,x,y)
        return x

def digit_ids(facts):
    return torch.tensor([(n//10,n%10,b) for n,b in facts],device='cuda')

@torch.inference_mode()
def pilot():
    s=Model()
    f=Detached(s)
    digits=digit_ids(DEV_GRID)
    a=torch.tensor([n*b for n,b in DEV_GRID],device='cuda')
    def evaluate(hh):
        y=f.readout(f.compute(digits,hh))-15
        valid=a>=100
        return (int(((y==a//100)&valid).sum()),int(((y==a//10)&~valid).sum()))
    print(len(a),int((a>=100).sum()))
    for base in [(ALL,ALL,ALL),(ALL,ALL,PAIR),((11,),(10,11),PAIR),((0,8,11),(0,6,8,10,11),PAIR)]:
        print(base,evaluate(base))
    # Development-only greedy deletion screen.
    current=[list(ALL),list(ALL),list(PAIR)]
    for size in range(28):
        candidates=[]
        for role in (0,1):
            for h in current[role]:
                altered=[list(v) for v in current]
                altered[role].remove(h)
                long,short=evaluate(altered)
                candidates.append((long,short,role,h))
        long,short,role,h=max(candidates)
        current[role].remove(h)
        print('pruned',role,h,long,short,current)
FOUR=((11,),(10,),PAIR)
@torch.inference_mode()
def evaluate():
    model=Model()
    f=Detached(model)
    with gzip.open(DATA/'ranking.json.gz') as a:
        groups=json.load(a)['groups']
    out=dict(meta=metadata(),training=DEV_GRID,test=TEST_GRID,readers=FOUR,
             attention=f.const['alpha'].tolist(),first={})
    for split,facts in [('dev',DEV_GRID),('test',TEST_GRID)]:
        x=digit_ids(facts)
        results=out['first'][split]={}
        def record(name,r):
            y=f.readout(r)
            results[name]=y.tolist()
            t=torch.tensor([n*b for n,b in facts],device='cuda')
            print(split,name,'long',int(((t>=100)&(y-15==t//100)).sum()),'short',int(((t<100)&(y-15==t//10)).sum()))
        record('four',f.compute(x,FOUR))
        record('unpruned',f.compute(x))
        record('all',f.compute(x,(ALL,ALL,ALL)))
        for j,readers in enumerate(FOUR):
            for h in readers:
                missing=[list(hh) for hh in FOUR]
                missing[j].remove(h)
                record('drop_'+str(h),f.compute(x,missing))
        blank=f.compute(x,((),(),()))
        left=f.compute(x,(*FOUR[:2],()))
        right=f.compute(x,((),(),PAIR))
        record('left',left)
        record('right',right)
        record('blank',blank)
        record('additive',(left.float()+right.float()-blank.float()).bfloat16())
        record('no_mlp',f.compute(x,FOUR,()))
        record('only20',f.compute(x,FOUR,(20,)))
        record('16_21',f.compute(x,FOUR,range(16,22)))
        for i in LAYERS:
            record('without_m'+str(i),f.compute(x,FOUR,[l for l in LAYERS if l!=i]))
        for k,g in groups.items():
            record('keep_'+k,f.compute(x,FOUR,units=g))
        record('block_top',f.compute(x,FOUR,units=sorted(set(range(4864))-set(groups['top']))))
    archive(DATA/'detached.json.gz',out)

if __name__=='__main__':
    if 'pilot' in sys.argv:pilot()
    else:evaluate()
