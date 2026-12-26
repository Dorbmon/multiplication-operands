"""Hold tokens or earlier computations fixed when changing the two units inputs."""
import time
import torch
from engine import Model, Batch, archive, metadata, ALL
from units import cases, independent, command, U_HEADS
from grid import chunks, DEMO
from detached import LAYERS, DEV_GRID, DATA
from decoder import summarize
from stress import raw_codes

@torch.inference_mode()
def run():
    s=Model()
    u,r=independent(s)
    text=raw_codes(s,['Digit: '])
    constants,_,_=summarize(s,DEV_GRID)
    means={i:constants['a'+str(i)][:,2].mean(0).bfloat16() for i in LAYERS if i>16}
    del constants
    ps=cases()
    out=dict(meta=metadata(),pairs=ps,ids={},third={})
    for j,c in enumerate(chunks(ps,400)):
        n,g,x,d=torch.tensor(c,device='cuda').T
        b=Batch(s,[(n,g) for n,g,x,d in c])
        target=Batch(s,[(n//10*10+x,d) for n,g,x,d in c]).run()
        clean=b.run()
        def store(name,z):out['ids'].setdefault(name,[]).extend(z.tolist())
        store('clean',clean)
        store('target',target)
        unit=u[x]
        right=r[x%5,d-1]
        main=command(unit,right)
        label=command(unit,text[d-1])
        def observe(key,fn):
            b.i=2
            b.past.crop(b.r+3)
            y=b.step(clean[:,1:2],fn).argmax(-1)
            out['third'].setdefault(key,[]).extend(y.tolist())
        def static(keep):
            def run(batch,add):
                main(batch,add)
                for i in keep:
                    add(batch.layers[i].self_attn.o_proj,lambda m,a,i=i:(means[i].expand_as(a[0]).contiguous(),),pre=True)
            return run
        observe('old_final',main)
        observe('label',label)
        for key,selected in [('later',range(17,24)),('22',[22]),('early',range(17,22)),('23',[23])]:
            observe('mean_'+key,static(selected))
        def replay(key,teacher,early):
            def act(batch,add):
                if batch.i==2 or early:main(batch,add)
            y=b.run(act,steps=3,teacher=teacher)[:,2]
            out['third'].setdefault(key,[]).extend(y.tolist())
        replay('old_all',clean,True)
        replay('new_final',target,False)
        replay('new_all',target,True)
        store('both',b.run(main))
        store('left10',b.run(command(unit,right,(0,8,10,11))))
        store('all',b.run(command(unit,right,ALL)))
        store('text',b.run(label))
        print(j,time.ctime())
    archive(DATA/'consistency.json.gz',out)

if __name__=='__main__':run()
