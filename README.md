# Paged Flash Attention Decode Kernel

A Triton decode-time attention kernel over a paged key/value cache. The repository includes a PyTorch correctness oracle, a PyTorch SDPA baseline, GPU implementation, tests, benchmark harness, and a Colab validation notebook.

## Repository layout

- `src/paged_attention/reference.py`: PyTorch reference and gathered-cache SDPA baseline.
- `src/paged_attention/triton_kernel.py`: Triton paged decode kernel using online softmax.
- `tests/`: CPU/reference correctness tests and a CUDA/Triton comparison test.
- `benchmarks/bench_decode.py`: latency and throughput benchmark.
- `benchmark-results/colab_gpu.json`: raw Tesla T4 benchmark output.
- `notebooks/colab_gpu_validation.ipynb`: repeatable Colab workflow.
- `.github/workflows/tests.yml`: CPU test workflow.

## Design

Inputs:
- Query: `[batch, heads, head_dim]`
- Physical K/V pages: `[num_pages, heads, page_size, head_dim]`
- `block_table[b, logical_page]` maps logical pages to physical pages.
- `seq_lens[b]` masks unused positions in the final page.

One Triton program handles each batch/head pair. It streams pages and maintains online-softmax state (running maximum, denominator, and weighted-value accumulator), avoiding a materialized score matrix.

## Install and test

Python 3.10+.

CPU/reference tests:
```bash
pip install -e '.[test]'
pytest -q
```

GPU kernel (use a CUDA-enabled PyTorch build and compatible Triton):
```bash
pip install -e '.[test,gpu]'
pytest -q
```

The Colab notebook deliberately preserves the CUDA-enabled PyTorch version provided by the runtime; it does not downgrade PyTorch.

## Latest Colab GPU run

Hardware: NVIDIA Tesla T4  
PyTorch: 2.14.1+cu130  
Configuration: batch=4, heads=8, head_dim=64, sequence_length=512

| Metric | PyTorch SDPA | Triton |
|---|---:|---:|
| Latency | 1.06498 ms | 0.48835 ms |
| Throughput | 3,755.95 tokens/s | 8,190.81 tokens/s |

This run records **118.08% higher throughput** and approximately **54.1% lower latency** than the included gathered-cache SDPA baseline. The raw measurements are in [benchmark-results/colab_gpu.json](benchmark-results/colab_gpu.json).

The Colab run reported **12 tests passed** (11 CPU/reference cases and one GPU/Triton comparison). A separate CPU-only run in the development environment reported 11 passed and skipped the GPU test.

## Reproduce the benchmark

```bash
python benchmarks/bench_decode.py \
  --batch 4 --heads 8 --head-dim 64 --page-size 16 \
  --seq-len 512 --warmup 20 --repeats 100 \
  --output benchmark-results/colab_gpu.json
```

The benchmark reports the exact GPU, PyTorch version, shape, latency, throughput, and observed throughput improvement. Repeat the run and test additional sequence lengths on the same GPU before treating a single measurement as a stable performance claim. Results are hardware-, software-, and workload-dependent.

## Scope and limitations

Decode only (one query token per sequence), head dimension up to 128, power-of-two page size up to 128. This is an experimental kernel, not a production serving engine. It does not implement prefill, cache allocation/eviction, GQA/MQA, or multi-token decode.
