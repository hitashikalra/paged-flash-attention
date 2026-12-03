import argparse,json,statistics
from pathlib import Path
import torch
from paged_attention import paged_attention_sdpa_baseline
try:
    from paged_attention import paged_attention_triton
except ImportError: paged_attention_triton=None

def bench(fn,warmup,repeats):
    for _ in range(warmup): fn()
    torch.cuda.synchronize(); s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True); vals=[]
    for _ in range(repeats):
        s.record(); fn(); e.record(); e.synchronize(); vals.append(s.elapsed_time(e))
    return statistics.median(vals)

p=argparse.ArgumentParser()
p.add_argument('--batch',type=int,default=4); p.add_argument('--heads',type=int,default=8)
p.add_argument('--head-dim',type=int,default=64); p.add_argument('--page-size',type=int,default=16)
p.add_argument('--seq-len',type=int,default=512); p.add_argument('--warmup',type=int,default=20)
p.add_argument('--repeats',type=int,default=100); p.add_argument('--output',default='')
a=p.parse_args()
if not torch.cuda.is_available(): raise SystemExit('CUDA GPU required')
mp=(a.seq_len+a.page_size-1)//a.page_size; pages=a.batch*mp
q=torch.randn(a.batch,a.heads,a.head_dim,device='cuda',dtype=torch.float16)
k=torch.randn(pages,a.heads,a.page_size,a.head_dim,device='cuda',dtype=torch.float16); v=torch.randn_like(k)
t=torch.arange(pages,device='cuda').reshape(a.batch,mp); lens=torch.full((a.batch,),a.seq_len,device='cuda')
r={'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'batch':a.batch,'heads':a.heads,'dim':a.head_dim,'seq_len':a.seq_len}
r['pytorch_sdpa_baseline_ms']=bench(lambda:paged_attention_sdpa_baseline(q,k,v,t,lens),a.warmup,a.repeats)
if paged_attention_triton:
    r['triton_ms']=bench(lambda:paged_attention_triton(q,k,v,t,lens),a.warmup,a.repeats)
    r['triton_tokens_per_sec']=a.batch*1000/r['triton_ms']
    r['pytorch_tokens_per_sec']=a.batch*1000/r['pytorch_sdpa_baseline_ms']
    r['throughput_improvement_pct']=(r['triton_tokens_per_sec']/r['pytorch_tokens_per_sec']-1)*100
print(json.dumps(r,indent=2))
if a.output:
    f=Path(a.output); f.parent.mkdir(parents=True,exist_ok=True); f.write_text(json.dumps(r,indent=2))
