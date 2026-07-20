# Spec Part 26: Multi-Threaded CPU Inference

## 1. Scope

This spec describes the multi-threading architecture added to `olm_model_eval` for
parallel CPU inference, and the Rust FFI/CLI integration.

## 2. Thread Pool Architecture

The thread pool is a persistent set of worker threads created once via
`olm_model_set_n_threads()` and reused across all `olm_model_eval()` calls.

### 2.1 Synchronization Model

Three `pthread_barrier_t` barriers per pool:

```
init_barrier    — initial handshake: main thread waits here until all workers
                  finish startup and enter the work-loop.
barrier         — work dispatch: main thread sets work parameters, then crosses
                  this barrier with all workers. All threads (including main)
                  then execute mt_eval_fn() with their assigned tid.
barrier2        — work completion: all threads cross this barrier after
                  mt_eval_fn() returns, ensuring no thread starts the next
                  eval iteration before all previous work is done.
```

### 2.2 Worker Lifecycle

```
Worker (tid = i+1):
  1. pthread_barrier_wait(init_barrier)    // tell main "I'm ready"
  2. loop:
     a. pthread_barrier_wait(barrier)      // wait for work
     b. if (stop) break
     c. mt_eval_fn(ctx with tid)
     d. pthread_barrier_wait(barrier2)     // signal done

Main thread:
  1. Create N-1 workers
  2. pthread_barrier_wait(init_barrier)    // wait for all workers
  3. For each eval call:
     a. Set tp->model/tokens/n_past/logits
     b. pthread_barrier_wait(barrier)      // dispatch work
     c. mt_eval_fn(ctx with tid=0)         // main works as thread 0
     d. pthread_barrier_wait(barrier2)     // wait for workers
```

### 2.3 Scratch Buffer Layout

The thread pool pre-allocates one large scratch buffer. Layout per eval:

```
Region         | Size            | Owner
embd           | n_embd * n_tok  | shared (thread 0 writes, all read)
q              | n_embd * n_tok  | per-thread portion
k              | n_kv_embd * n_tok | per-thread portion
v              | n_kv_embd * n_tok | per-thread portion
temp           | per-thread      | thread-local (offset = buf0_off + tid * per_thread_temp)
```

`per_thread_temp` must fit: `n_embd * 2 + n_ff * 2 + total_kv` floats.

## 3. Parallelization Strategy

### 3.1 Matmul (QKV, output proj, FFN gate/up/down)

Matrix-vector multiply `dst[i] = sum_j W[i][j] * x[j]` for `i in [0, m)`:
- Split output rows `m` across threads in contiguous chunks of size `ceil(m / n_threads)`.
- Each thread reads the full input vector `x` (shared, read-only) and its portion
  of `W`.
- No synchronization needed within the matmul (threads write disjoint output regions).

### 3.2 Attention Heads

Each head `h` computes independently:
- Score: `dot(q[h*d : (h+1)*d], K[j*h_kv*d : (j+1)*h_kv*d + h_offset])` for each `j`
- Output: `sum_j score[j] * V[j*h_kv*d + ...]`
- Heads distributed across threads via contiguous chunks.

### 3.3 RMS Norm / SiLU / Element-Wise

Split elements `n_embd` or `n_ff` across threads. Each thread reads/writes a
contiguous sub-range.

### 3.4 Synchronization Points per Layer

1. After RMS norm (all threads must finish before QKV uses norm output)
2. After QKV + RoPE (all threads must finish before cache store + attention)
3. After KV cache store (thread 0 only; barrier ensures it's done before attention)
4. After attention
5. After output projection + residual
6. After FFN norm
7. After FFN gate + up
8. After SiLU + element-wise multiply
9. After FFN down + residual

Total: 9 barriers per layer (16 layers → 144 barriers per eval call).

## 4. Limitations & Future Work

### 4.1 Output Projection Not Parallelized
The output vocabulary projection (`n_vocab × n_embd`, ~263M F32 operations for 128K
vocabulary) runs on thread 0 only. This becomes the dominant cost at ~60% of total
time for large-vocabulary models. To parallelize:

```c
// Split n_vocab rows across threads, each writing logits[i] = sum_j W[i][j] * x[j]
// Requires atomic-free design since logits array is disjoint per thread.
// Final: thread 0 writes its part, other threads write theirs.
// No fence needed if each thread's logits range is fixed at dispatch time.
```

### 4.2 Quantized Matmul Threading
The assembly kernels (`dot_q4_0_avx512.S`, etc.) are not yet used in the threaded
path. They could be called in parallel from each thread for additional speedup.

### 4.3 NUMA Awareness
On multi-socket systems, thread affinity should be set to avoid remote memory access
penalties. Currently no `pthread_setaffinity_np` call is made.

### 4.4 Dynamic Thread Count Adjustment
`olm_model_set_n_threads()` currently destroys and recreates the pool. Could be
optimized to resize without full teardown.

## 5. FFI Integration

```c
// C API (ollasm-model.h)
void olm_model_set_n_threads(struct olm_model *m, int n_threads);

// Rust bindings (lib.rs)
pub fn olm_model_set_n_threads(m: *mut c_void, n_threads: i32);

impl Model {
    pub fn set_n_threads(&self, n: i32);
}

impl AutoregressiveGenerator {
    pub fn with_threads(path, params, n_threads) -> Result<Self, String>;
    pub fn set_n_threads(&mut self, n: i32);
}
```

CLI integration adds `--threads N` flag to `run` and `chat` subcommands.
