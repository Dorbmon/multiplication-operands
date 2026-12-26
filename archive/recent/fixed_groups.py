"""Batch-independent grouped linear products for the 256 Qwen4 experts.

On the A6000, vendor GEMM selection can change with the number of tokens
routed to each expert, leading to different bf16 rounding even for a row
with unchanged inputs. Keep the same reduction tree for every input row.
This changes only the grouped matrix products of the inference backend.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _group_mm(A,B,C,Offsets,Ends,K:tl.constexpr,N:tl.constexpr,
              M_tile:tl.constexpr,N_tile:tl.constexpr,K_tile:tl.constexpr):
    block=tl.program_id(0)
    columns=tl.program_id(1)*N_tile+tl.arange(0,N_tile)
    # Ends contains cumulative tile counts, including empty groups.
    group=tl.sum((tl.load(Ends+tl.arange(0,256))<=block).to(tl.int32),axis=0)
    if group>=256:
        return
    lo=tl.load(Offsets+group-1,mask=group>0,other=0)
    hi=tl.load(Offsets+group)
    tile0=tl.load(Ends+group-1,mask=group>0,other=0)
    rows=lo+(block-tile0)*M_tile+tl.arange(0,M_tile)
    accum=tl.full((M_tile,N_tile),0.,tl.float32)
    for step in range(K//K_tile):
        k=tl.arange(0,K_tile)+step*K_tile
        left=tl.load(A+rows[:,None]*K+k[None,:],mask=rows[:,None]<hi,other=0.)
        right=tl.load(B+(group*N+columns[None,:])*K+k[:,None])
        accum=tl.dot(left,right,accum)
    tl.store(C+rows[:,None]*N+columns[None,:],accum,mask=rows[:,None]<hi)

def fixed_mm(input,weight,offs):
    m,k=input.shape
    groups,kw,n=weight.shape
    assert (groups,kw)==(256,k) and offs.shape==(256,)
    assert input.dtype==weight.dtype==torch.bfloat16 and k%64==n%128==0
    assert input.is_contiguous() and weight.transpose(-2,-1).is_contiguous()
    result=input.new_empty(m,n)
    tile=32
    Counts=torch.diff(offs,prepend=offs.new_zeros(1))
    ends=torch.cumsum((Counts+tile-1)//tile,0,dtype=torch.int32)
    _group_mm[(triton.cdiv(m,tile)+255,n//128)](
          input,weight,result,offs,ends,k,n,tile,128,64,num_warps=4,num_stages=3)
    return result

def enable():
    from transformers.integrations import moe
    moe._grouped_mm=fixed_mm

if __name__=='__main__':
    torch.manual_seed(73)
    torch.backends.cuda.matmul.allow_tf32=False
    for k,n in [(2048,1024),(512,2048)]:
        def random(*shape):return torch.randn(*shape,dtype=torch.bfloat16,device='cuda')*.02
        w=random(256,n,k)
        ns=torch.randint(0,114,(256,),device='cuda')
        ns[:6]=torch.tensor([0,1,31,32,33,1001],device='cuda')
        ns[-2:]=0
        a=random(int(ns.sum()),k)
        offsets=ns.cumsum(0,dtype=torch.int32)
        r=fixed_mm(a,w.mT,offsets)
        assert torch.isfinite(r).all()
        y=torch.cat([x.float()@v.float().T for x,v in zip(a.split(ns.tolist()),w)])
        torch.testing.assert_close(r.float(),y,atol=1e-6,rtol=.004)
        b=torch.cat([x.repeat(2,1) for x in a.split(ns.tolist())])
        z=fixed_mm(b,w.mT,offsets*2)
        ref=torch.cat([x.repeat(2,1) for x in r.split(ns.tolist())])
        assert torch.equal(z,ref)
        print('verified',k,n,len(a),(y-r.float()).abs().max().item())
