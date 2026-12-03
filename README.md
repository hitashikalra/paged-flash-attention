# Paged Flash Attention Decode Kernel

Triton decode-time attention over a paged key/value cache, with a PyTorch SDPA baseline, correctness tests, and a benchmark harness.

## Latest Colab GPU run

Hardware: NVIDIA Tesla T4  
PyTorch: 2.14.1+cu130  
Configuration: batch=4, heads=8, head_dim=64, sequence_length=512

| Metric | PyTorch SDPA | Triton |
|---|---:|---:|
| Latency | 1.06498 ms | 0.48835 ms |
| Throughput | 3,755.95 tokens/s | 8,190.81 tokens/s |

The recorded throughput improvement for this run is **118.08%**. The corresponding latency reduction is approximately **54.1%**.

The machine-readable measurements are in [benchmark-results/colab_gpu.json](benchmark-results/colab_gpu.json).

## Validation caveats

- The uploaded Colab run reports **12 tests passed**.
- These numbers are from one reported benchmark configuration/run; repeat runs and additional shapes are needed before treating them as a stable performance claim.
- The 28% resume target is exceeded in this particular run, but this result alone does not establish reproducibility across machines or workloads.
- The benchmark compares the Triton implementation with PyTorch SDPA for the recorded configuration. It should not be generalized to all decode workloads.

## Reproduce

Use the included Colab notebook and project source bundle. Select a CUDA GPU runtime, install dependencies compatible with the runtime, run correctness tests, then run the benchmark with the same batch/head/dimension/sequence-length settings. Preserve the resulting JSON and GPU/software metadata.
