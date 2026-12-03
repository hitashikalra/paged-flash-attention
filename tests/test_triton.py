import pytest, torch
pytest.importorskip('triton')
from paged_attention import paged_attention_reference, paged_attention_triton
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA GPU unavailable')
def test_triton_matches_reference():
    q=torch.randn(2,4,32,device='cuda',dtype=torch.float16)
    k=torch.randn(8,4,16,32,device='cuda',dtype=torch.float16); v=torch.randn_like(k)
    t=torch.tensor([[0,1,2,3],[4,5,6,7]],device='cuda'); l=torch.tensor([47,29],device='cuda')
    torch.testing.assert_close(paged_attention_triton(q,k,v,t,l),
        paged_attention_reference(q,k,v,t,l),atol=3e-2,rtol=3e-2)
