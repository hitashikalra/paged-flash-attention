import math
import torch

def paged_attention_reference(q, k_cache, v_cache, block_table, seq_lens, scale=None):
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("expected q[B,H,D] and matching cache[P,H,S,D]")
    b, h, d = q.shape
    pages, kh, page_size, kd = k_cache.shape
    if (h, d) != (kh, kd) or block_table.ndim != 2 or block_table.shape[0] != b:
        raise ValueError("incompatible query/cache/block table shapes")
    if seq_lens.shape != (b,):
        raise ValueError("seq_lens must have shape [batch]")
    if torch.any(seq_lens < 0) or torch.any(seq_lens > block_table.shape[1] * page_size):
        raise ValueError("sequence length exceeds block table capacity")
    if block_table.numel() and (torch.any(block_table < 0) or torch.any(block_table >= pages)):
        raise ValueError("invalid physical page id")
    scale = float(scale if scale is not None else 1.0 / math.sqrt(d))
    result = []
    for bi in range(b):
        n = int(seq_lens[bi].item())
        if n == 0:
            result.append(torch.zeros_like(q[bi])); continue
        npages = (n + page_size - 1) // page_size
        ids = block_table[bi, :npages].long()
        keys = k_cache.index_select(0, ids).permute(1,0,2,3).reshape(h,-1,d)[:,:n]
        vals = v_cache.index_select(0, ids).permute(1,0,2,3).reshape(h,-1,d)[:,:n]
        scores = torch.einsum("hd,hnd->hn", q[bi].float(), keys.float()) * scale
        probs = torch.softmax(scores, dim=-1)
        result.append(torch.einsum("hn,hnd->hd", probs, vals.float()).to(q.dtype))
    return torch.stack(result)


def paged_attention_sdpa_baseline(q, k_cache, v_cache, block_table, seq_lens):
    """Gather logical KV history into contiguous tensors and call PyTorch SDPA."""
    import torch.nn.functional as F
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("invalid query/cache shapes")
    b, h, d = q.shape
    pages, kh, page_size, kd = k_cache.shape
    if (h, d) != (kh, kd) or block_table.shape[0] != b or seq_lens.shape != (b,):
        raise ValueError("incompatible query/cache/table shapes")
    outputs = []
    for bi in range(b):
        length = int(seq_lens[bi].item())
        if length == 0:
            outputs.append(torch.zeros_like(q[bi])); continue
        n_pages = (length + page_size - 1) // page_size
        ids = block_table[bi, :n_pages].to(torch.long)
        keys = k_cache.index_select(0, ids).permute(1,0,2,3).reshape(h,-1,d)[:,:length]
        values = v_cache.index_select(0, ids).permute(1,0,2,3).reshape(h,-1,d)[:,:length]
        result = F.scaled_dot_product_attention(q[bi].unsqueeze(1), keys, values, dropout_p=0.0)
        outputs.append(result.squeeze(1))
    return torch.stack(outputs)
