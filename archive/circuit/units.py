"""A four-outcome test of multiplication modulo 10 at a single generation step."""
import time
import gzip,json
import torch
from engine import Model,Batch,archive,metadata,PAIR,ALL
from detached import TEST_GRID,DEV_GRID,LAYERS,DATA
from grid import chunks
from channels import unembed
from circuit_test import codebook

U_HEADS=(0,8,11)
def independent(model):
    # Unit codes have no right operand. Multiplier codes have no examples
    # with the requested unit or its shift by five.
    tokens=torch.tensor([model.template+[15+t,15+u] for u in range(10) for t in (2,5,8)],device='cuda')
    units=model.m.model(tokens,use_cache=True).past_key_values.layers[16].values[:,:,-1]
    u=units.view(10,3,2,64).float().mean(1)
    v=model.bank(DEV_GRID)['v'][:,0].view(-1,2,64).float()
    n,b=torch.tensor(DEV_GRID,device='cuda').T
    r=torch.stack([torch.stack([v[(b==d)&(n%5!=j)].mean(0) for d in range(1,10)]) for j in range(5)])
    return u,r

def cases():
    return [(n,b,x,d) for n,b in TEST_GRID if n*b>=100 for x in range(10) for d in range(1,10)
        if len({n*b%10,n*d%10,x*b%10,x*d%10})==4]

def command(u,r,heads=U_HEADS,right=PAIR):
    def apply(b,add):
        if heads:b.value_edge(add,u,heads,offset=-2)
        if right:b.value_edge(add,r,right)
    return apply

def clamp(how,states,which,condition=None,subset=None):
    def modify(b,add):
        if condition is not None:condition(b,add)
        def value(i):
            if how=='clean':return states['base'][i]
            if how=='joint':return states['both'][i]
            if how=='add':
                return (states['left'][i].float()+states['right'][i].float()-states['base'][i].float()).bfloat16()
            raise ValueError(how)
        for i in which:
            if subset is None:
                add(b.layers[i].mlp,lambda m,a,h,i=i:value(i))
            else:
                def switch(m,a):
                    h=a[0].clone()
                    h[:,:,subset]=value('z')[:,:,subset]
                    return (h,)
                add(b.layers[i].mlp.down_proj,switch,pre=True)
    return modify

def evaluate(s,c,ubook,rbook,top):
    n,b,x,d=torch.tensor(c,device='cuda').T
    base=Batch(s,[(n,b) for n,b,_,_ in c])
    clean=base.run()
    # Crop to the end of the first generated digit. The second is the query
    # in all conditions. A third digit is never supplied as input.
    base.i=2
    u=ubook[x]
    r=rbook[x%5,d-1]
    states={}
    tokens={}
    def predict(key,fn=None,record=False):
        def configure(batch,add):
            if fn is not None:fn(batch,add)
            if not record:return
            states[key]={}
            def keep(i,y):states[key][i]=y.clone()
            for i in LAYERS:
                add(batch.layers[i].mlp,lambda m,a,h,i=i:keep(i,h))
            add(batch.layers[20].mlp.down_proj,lambda m,a:keep('z',a[0]),pre=True)
        base.past.crop(base.r+3)
        scores=base.step(clean[:,1:2],configure)
        tokens[key]=scores.argmax(-1).tolist()
    both=command(u,r)
    predict('base',record=True)
    assert clean[:,2].tolist()==tokens['base']
    predict('left',command(u,r,right=()),True)
    predict('right',command(u,r,heads=()),True)
    predict('both',both,True)
    for k,left,right in [('min',(11,),(7,)),('h7',U_HEADS,(7,)),('h8',U_HEADS,(8,)),
                         ('h11',(11,),PAIR),('other',U_HEADS,tuple(i for i in ALL if i not in PAIR)),
                         ('full',ALL,ALL)]:
        predict(k,command(u,r,left,right))
    for i in LAYERS:
        predict(f'fix{i}',clamp('clean',states,[i],both))
        predict(f'add{i}',clamp('add',states,[i],both))
        predict(f'insert{i}',clamp('joint',states,[i]))
    predict('fix_top',clamp('clean',states,[20],both,top))
    predict('keep_top',clamp('clean',states,[20],both,sorted(set(range(4864))-set(top))))
    predict('add_stack',clamp('add',states,LAYERS,both))
    predict('fix_rest',clamp('clean',states,[i for i in LAYERS if i!=20],both))
    predict('insert_stack',clamp('joint',states,LAYERS))
    return clean.tolist(),tokens

@torch.inference_mode()
def run():
    s=Model()
    u,r=independent(s)
    top=json.load(gzip.open(DATA/'ranking.json.gz'))['groups']['top']
    ps=cases()
    out=dict(meta=metadata(),pairs=ps,clean=[],first={})
    for j,c in enumerate(chunks(ps,400)):
        clean,scores=evaluate(s,c,u,r,top)
        out['clean'].extend(clean)
        for k,v in scores.items():out['first'].setdefault(k,[]).extend(v)
        print(j,time.ctime())
    archive(DATA/'units.json.gz',out)
if __name__=='__main__':run()
