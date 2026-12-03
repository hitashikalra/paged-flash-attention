# Architecture

The kernel launches one Triton program per batch/head pair. Each program loads its query vector, walks the logical pages listed in `block_table`, masks tokens beyond `seq_lens`, and updates online-softmax state (running maximum, denominator, and weighted-value accumulator). It writes one output vector per batch/head.

```mermaid
flowchart LR
  Q[Query vectors] --> K[One Triton program per batch/head]
  BT[Block table] --> P[Logical page lookup]
  SL[Sequence lengths] --> M[Valid-token mask]
  KV[Paged K/V cache] --> P
  P --> T[Page-by-page tile loads]
  M --> T
  T --> O[Online softmax update]
  O --> Y[Attention output]
```
