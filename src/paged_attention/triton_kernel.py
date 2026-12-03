import math
import torch
import triton
import triton.language as tl

@triton.jit
def _decode(Q,K,V,T,L,O, sqb:tl.constexpr, sqh:tl.constexpr,
            skp:tl.constexpr, skh:tl.constexpr, sks:tl.constexpr, skd:tl.constexpr,
            svp:tl.constexpr, svh:tl.constexpr, svs:tl.constexpr, svd:tl.constexpr,
            stb:tl.constexpr, H:tl.constexpr, D:tl.constexpr, PS:tl.constexpr,
            MP:tl.constexpr, SCALE:tl.constexpr, BD:tl.constexpr, BN:tl.constexpr):
    b=tl.program_id(0); h=tl.program_id(1)
    od=tl.arange(0,BD)
    q=tl.load(Q+b*sqb+h*sqh+od, od<D, 0).to(tl.float32)
    length=tl.load(L+b).to(tl.int32)
    if length == 0:
        tl.store(O+b*H*D+h*D+od, 0.0, od<D)
        return
    m=tl.full((),-float('inf'),tl.float32)
    denom=tl.full((),0.,tl.float32)
    acc=tl.zeros((BD,),tl.float32)
    for lp in range(MP):
        start=lp*PS
        valid_page=start<length
        pp=tl.load(T+b*stb+lp, valid_page, 0).to(tl.int32)
        on=tl.arange(0,BN); pos=start+on
        mask=(pos<length)&valid_page
        kp=K+pp*skp+h*skh+on[:,None]*sks+od[None,:]*skd
        vp=V+pp*svp+h*svh+on[:,None]*svs+od[None,:]*svd
        kk=tl.load(kp,mask[:,None]&(od[None,:]<D),0).to(tl.float32)
        vv=tl.load(vp,mask[:,None]&(od[None,:]<D),0).to(tl.float32)
        scores=tl.sum(kk*q[None,:],axis=1)*SCALE
        scores=tl.where(mask,scores,-float('inf'))
        mn=tl.maximum(m,tl.max(scores,axis=0))
        alpha=tl.exp(m-mn)
        p=tl.where(mask,tl.exp(scores-mn),0.)
        denom=alpha*denom+tl.sum(p,axis=0)
        acc=alpha*acc+tl.sum(p[:,None]*vv,axis=0)
        m=mn
    tl.store(O+b*H*D+h*D+od,acc/tl.maximum(denom,1.e-20),od<D)

def paged_attention_triton(q,k_cache,v_cache,block_table,seq_lens,scale=None):
    if not q.is_cuda: raise ValueError("CUDA tensors required")
    if q.ndim!=3 or k_cache.ndim!=4 or v_cache.shape!=k_cache.shape: raise ValueError("invalid shapes")
    b,h,d=q.shape; p,kh,ps,kd=k_cache.shape
    if h!=kh or d!=kd or d>128: raise ValueError("head_dim must match and be <=128")
    if ps>128 or ps&(ps-1): raise ValueError("page_size must be power of two <=128")
    if block_table.shape[0]!=b or seq_lens.shape!=(b,): raise ValueError("invalid table/length shapes")
    if block_table.shape[1] == 0: raise ValueError("block_table must have at least one page column")
    if torch.any(seq_lens < 0) or torch.any(seq_lens > block_table.shape[1] * ps): raise ValueError("sequence length exceeds block table capacity")
    if torch.any(block_table < 0) or torch.any(block_table >= p): raise ValueError("block_table contains invalid page ids")
    if any(x.device!=q.device for x in (k_cache,v_cache,block_table,seq_lens)): raise ValueError("all tensors must share device")
    q=q.contiguous(); k_cache=k_cache.contiguous(); v_cache=v_cache.contiguous()
    table=block_table.to(torch.int32).contiguous(); lens=seq_lens.to(torch.int32).contiguous()
    out=torch.empty_like(q)
    _decode[(b,h)](q,k_cache,v_cache,table,lens,out,q.stride(0),q.stride(1),
        k_cache.stride(0),k_cache.stride(1),k_cache.stride(2),k_cache.stride(3),
        v_cache.stride(0),v_cache.stride(1),v_cache.stride(2),v_cache.stride(3),
        table.stride(0),h,d,ps,table.shape[1],float(scale or 1/math.sqrt(d)),
        triton.next_power_of_2(d),ps,num_warps=4)
    return out
