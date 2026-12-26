"""Expose a single prompt position to the only attention path after block 16."""
import sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent/'circuit'),str(ROOT.parent)]
from engine import Model,PAIR,metadata,archive,plus
from circuit_test import codebook,controlled,ALL_M,CHAIN
from graph import NEW
from paths import references,triple
from grid import chunks

LATE=(0,4,6)

def communication(mode,which='kv',query=False,step=None):
    def configure(b,add,n):
        layer=b.layers[22]
        att=layer.self_attn
        def restore(m,a,h):return torch.cat((h[n:],h[n:]))
        # Values in the KV cache at R and earlier positions were never
        # changed. At E store the chosen entries, but do not use them yet.
        if not query:add(att.q_proj,restore)
        if b.i or 'k' not in which:add(att.k_proj,restore)
        if b.i or 'v' not in which:add(att.v_proj,restore)
        if b.i==0 or step is not None and b.i!=step:add(att.o_proj,restore)
        if b.i or mode=='all':return
        y={}
        for j in (20,21):
            def capture(m,a,h,j=j):y[j]=h.clone()
            add(b.layers[j].mlp,capture)
        def read(m,args):y['pre']=args[0].clone()
        add(b.layers[21].post_attention_layernorm,read,pre=True)
        def change(m,a):
            z=a[0].clone()
            # Only E changes. This hook is on the norm used to construct
            # Q,K,V, leaving the residual skip unchanged.
            def delta(q):return y[q][:n,-1].float()-y[q][n:,-1].float()
            src=z[n:,-1]
            val=z[:n,-1]
            if mode=='only20':val=plus(src,delta(20))
            elif mode=='only21':val=plus(src,delta(21))
            elif mode=='except20':val=plus(val,-delta(20))
            elif mode=='except21':val=plus(val,-delta(21))
            elif mode in ['via20','exclude20']:
                full=y['pre']
                g=b.layers[21]
                # Evaluate M21 at the clean input shifted solely by M20,
                # or the edited input with just M20's change removed.
                inp=full.clone()
                inp[:n,-1]=(plus(full[n:,-1],delta(20)) if mode=='via20' else plus(full[:n,-1],-delta(20)))
                out=g.mlp(g.post_attention_layernorm(inp))
                val=plus(src,out[:n,-1].float()-out[n:,-1].float())
            else:raise ValueError(mode)
            z[:n,-1]=val
            return (z,)
        add(layer.input_layernorm,change,pre=True)
    return configure

def evaluate(b,mean,ps,full):
    v=mean[[d-1 for n,t,d in ps]]
    def test(early=PAIR,late=LATE,mlps=ALL_M,mode='all',**kw):
        return controlled(b,v,mlps,heads=early,attn={22:late},stop=communication(mode,**kw))
    yield 'clean',b.run()[:len(v)]
    yield 'unrestricted',controlled(b,v,None)
    yield 'stack',controlled(b,v,ALL_M)
    yield 'free_reads',controlled(b,v,ALL_M,attn={22:LATE})
    yield 'bounded',test()
    yield 'V',test(which='v')
    yield 'K',test(which='k')
    yield 'only21',test(mode='only21')
    yield 'except21',test(mode='except21')
    yield 'triad',controlled(b,v,[20])
    yield 'triad_late',test(mlps=[20])
    yield 'chain',test(mlps=CHAIN)
    if not full:return
    yield 'query',test(query=True)
    yield 'tens',test(step=1)
    yield 'units',test(step=2)
    yield 'only20',test(mode='only20')
    yield 'except20',test(mode='except20')
    yield 'via20',test(mode='via20')
    yield 'exclude20',test(mode='exclude20')
    yield 'null',test(early=())
    for h in PAIR:yield 'drop_r'+str(h),test(early=tuple(i for i in PAIR if i!=h))
    for h in LATE:yield 'drop_e'+str(h),test(late=tuple(i for i in LATE if i!=h))
    for i in ALL_M:yield 'drop_m'+str(i),test(mlps=tuple(j for j in ALL_M if j!=i))

@torch.inference_mode()
def run(tag):
    s=Model()
    book=codebook(s)
    if tag=='new':
        del s
        s=Model(NEW)
    else:assert tag=='original'
    ps=triple('test')
    out=dict(meta=metadata(),prefix=s.prefix,tag=tag,pairs=ps,bs=240,ids={})
    for j,c in enumerate(chunks(ps,240)):
        target,_,b=references(s,c)
        out['ids'].setdefault('target',[]).extend(target.tolist())
        for k,v in evaluate(b,book,c,tag=='original'):
            out['ids'].setdefault(k,[]).extend(v.tolist())
        if tag=='original':assert out['ids']['clean']==out['ids']['null']
        del b
        print(tag,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(ROOT/'data'/f'bounded_{tag}.json.gz',out)
if __name__=='__main__':
    for tag in sys.argv[1:]:run(tag)
