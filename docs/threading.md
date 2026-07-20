# Multi-Threaded Inference

OLLASM supports parallel CPU inference using POSIX threads (pthreads). This document
explains how threading works and how to configure it.

## Overview

The inference engine (`olm_model_eval`) parallelizes the following operations across
available CPU cores:

- **Q/K/V projections**: 3 matrix-vector multiplies per layer, split across threads by
  output rows.
- **Attention heads**: each head's score-and-weighted-sum is independent; heads are
  distributed across threads.
- **Output projection**: split across output rows.
- **FFN gate/up projections**: 2 matrix-vector multiplies split across output rows.
- **SiLU activation + element-wise multiply**: split across elements.
- **FFN down projection**: split across output rows.
- **RMS norm and residual adds**: split across elements.

Operations that are not parallelized (run on thread 0 only):
- Token embedding lookup (memcpy, negligible)
- KV cache store (memcpy, negligible)
- Output vocabulary projection (n_vocab x n_embd matmul — the largest single
  operation; parallelization is planned but not yet implemented in this path)

## Usage

Pass `--threads N` to any inference command:

```bash
# Single-threaded (default)
./ollasm run --model model.gguf --prompt "Hello" --max-tokens 128 --threads 1

# Use all 4 CPU cores
./ollasm run --model model.gguf --prompt "Hello" --max-tokens 128 --threads 4

# Interactive chat with threads
./ollasm chat --model model.gguf --threads 4
```

## Performance Notes

- Speedup is most noticeable on models with many layers and large embedding dimensions
  (n_embd >= 2048).
- The output projection (n_vocab x n_embd, typically 128K x 2048) is currently
  single-threaded. This becomes the dominant cost for large-vocabulary models.
- Wall-clock speedup on a 4-core system is typically 1.3x–1.8x depending on model size
  and memory bandwidth.

## Implementation

Thread pool is created once at model load time and reused across all eval calls.
Workers synchronize via `pthread_barrier_t` (3 barriers: init, work-dispatch,
work-complete). Each thread has its own scratch buffer region (no shared mutable state).

Key files:
- `src/core/ollasm-model.h` — `struct olm_threadpool`, `olm_model_set_n_threads()`
- `src/core/ollasm-model.c` — `mt_eval_fn()` parallel work function
- `src/orchestrator/src/lib.rs` — `Model::set_n_threads()`,
  `AutoregressiveGenerator::with_threads()`
- `src/orchestrator/src/bin/ollasm.rs` — `--threads` CLI flag
