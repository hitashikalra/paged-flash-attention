import pytest
import torch
from paged_attention import paged_attention_reference

@pytest.mark.parametrize("batch,heads,dim,page_size,lengths", [
    (1, 1, 8, 4, [1]), (1, 2, 16, 8, [8]), (2, 2, 16, 8, [9, 3]),
    (2, 3, 32, 16, [37, 21]), (1, 4, 64, 16, [31]),
    (2, 1, 8, 4, [0, 7]), (1, 2, 32, 8, [16]),
    (2, 4, 64, 16, [33, 64]), (1, 1, 16, 4, [4]),
])
def test_reference_matches_dense(batch, heads, dim, page_size, lengths):
    torch.manual_seed(4)
    max_pages = max(1, max((n + page_size - 1)//page_size for n in lengths))
    num_pages = batch * max_pages
    q = torch.randn(batch, heads, dim)
    k = torch.randn(num_pages, heads, page_size, dim)
    v = torch.randn_like(k)
    table = torch.arange(num_pages).reshape(batch, max_pages)
    lens = torch.tensor(lengths)
    out = paged_attention_reference(q, k, v, table, lens)
    for i, n in enumerate(lengths):
        if n == 0:
            assert torch.equal(out[i], torch.zeros_like(out[i])); continue
        ids = table[i, :(n + page_size - 1)//page_size]
        kk = k[ids].permute(1,0,2,3).reshape(heads,-1,dim)[:,:n]
        vv = v[ids].permute(1,0,2,3).reshape(heads,-1,dim)[:,:n]
        probs = torch.softmax(torch.einsum('hd,hnd->hn',q[i],kk)/dim**0.5,-1)
        expected = torch.einsum('hn,hnd->hd',probs,vv)
        torch.testing.assert_close(out[i], expected, atol=1e-5, rtol=1e-5)

def test_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        paged_attention_reference(torch.randn(2,8), torch.randn(1,1,4,8), torch.randn(1,1,4,8), torch.tensor([[0]]), torch.tensor([2]))
    with pytest.raises(ValueError):
        paged_attention_reference(torch.randn(1,1,8), torch.randn(1,1,4,8), torch.randn(1,1,4,8), torch.tensor([[2]]), torch.tensor([2]))

def test_sdpa_baseline_matches_reference():
    from paged_attention import paged_attention_sdpa_baseline
    torch.manual_seed(9)
    q=torch.randn(2,2,16); k=torch.randn(4,2,8,16); v=torch.randn_like(k)
    table=torch.tensor([[0,1],[2,3]]); lengths=torch.tensor([13,8])
    expected=paged_attention_reference(q,k,v,table,lengths)
    actual=paged_attention_sdpa_baseline(q,k,v,table,lengths)
    torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
