# Spec Part 25: Beta Inference Pipeline — Architecture & Implementation

## 1. Scope

This document describes the inference pipeline changes that moved ollasm-core from
proof-of-concept to beta: wiring the C inference engine into the Rust orchestrator,
enabling real model loading, vocabulary loading, tokenization, and autoregressive generation.

## 2. Architecture Overview

```
User Input (text)
    |
    v
Rust CLI / API Server
    |
    v
Vocab::load_from_model(path) ── FFI ──> C: olm_vocab_load_from_model_file(path)
    |                                        - Reads GGUF metadata (tokenizer.ggml.*)
    |                                        - Populates token hash table
    |                                        - Loads BPE merge ranks
    |                                        - Sets special token IDs (BOS/EOS/PAD)
    v
Vocab::encode(text) ── FFI ──> C: olm_vocab_encode(vocab, text, ...)
    |                             - BPE or SPM encoding
    |                             - Byte fallback (<0x%02X> or raw byte)
    v
Token IDs [i32]
    |
    v
Model::load(path) ── FFI ──> C: olm_model_load(path)
    |                             - Reads GGUF tensors
    |                             - Dequantizes weights to F32
    |                             - Builds KV cache
    v
Model::eval(tokens, n_past, logits) ── FFI ──> C: olm_model_eval(model, tokens, n_tokens, n_past, logits)
    |                                               - Embedding lookup
    |                                               - Per-layer: RMS norm → Q/K/V → RoPE → attention → FFN
    |                                               - Output norm → output projection
    v
Logits [f32; n_vocab]
    |
    v
Sampler::sample_with_context(logits, prev_tokens) ── FFI ──> C: olm_sampler_apply(...)
    |                                                           - Temperature, top-k, top-p, min-p, etc.
    v
Next Token ID (i32)
    |
    v
Vocab::id_to_token(token) ── FFI ──> C: olm_vocab_id_to_token(vocab, id, ...)
    |
    v
Output Text (streaming or batched)
```

## 3. Key Components Modified

### 3.1 `ollasm-vocab.c` — Vocabulary Loading from Model

**New function**: `olm_vocab_load_from_model_file(const char *path)`

Loads tokenizer metadata from a GGUF model file by:
1. Opening the file via `olm_init_from_file` with `no_alloc=true` (metadata only)
2. Determining vocab type (`tokenizer.ggml.model`): gpt2→BPE, llama→SPM, etc.
3. Reading `tokenizer.ggml.tokens` (string array) and adding each token
4. Reading `tokenizer.ggml.scores` (float array) and assigning scores
5. Reading `tokenizer.ggml.merges` (string array, BPE only), parsing "a b" format into merge ranks
6. Reading special token IDs: `tokenizer.ggml.bos_token_id`, `tokenizer.ggml.eos_token_id`,
   `tokenizer.ggml.padding_token_id` (with fallback to shorter key names)

**BPE encoder fix**: The byte token lookup now tries the raw byte as a single-character string
first, then falls back to `<0x%02X>` format. This handles both GPT-2 style (raw bytes)
and LLaMA style (hex-escaped) token conventions.

### 3.2 `ollasm-model.c` — LLaMA Inference Engine

**Existing functions** (now wired into the pipeline):
- `olm_model_load(path)`: Reads GGUF model, identifies architecture, loads all weight tensors
  with dequantization to F32, builds KV cache and scratch buffers.
- `olm_model_eval(model, tokens, n_tokens, n_past, logits)`: Runs full forward pass:
  - Token embedding lookup
  - Per-layer: RMS norm → QKV projection → RoPE → KV cache → attention → output projection → residual
  - Per-layer: FFN norm → gate/up projection → SiLU → down projection → residual
  - Final RMS norm → output projection → logits
- `olm_model_free(model)`: Frees all allocated memory

**Tensor naming convention**: LLaMA architecture GGUF names are used:
`blk.{i}.attn_norm.weight`, `blk.{i}.attn_q.weight`, `blk.{i}.attn_k.weight`,
`blk.{i}.attn_v.weight`, `blk.{i}.attn_output.weight`, `blk.{i}.ffn_gate.weight`,
`blk.{i}.ffn_up.weight`, `blk.{i}.ffn_down.weight`, `blk.{i}.ffn_norm.weight`,
`token_embd.weight`, `output_norm.weight`, `output.weight`.

### 3.3 `orchestrator/src/lib.rs` — Rust AutoregressiveGenerator

**Rewritten to use C inference engine**:

```rust
pub struct AutoregressiveGenerator {
    model: *mut c_void,     // C: olm_model
    vocab: Vocab,           // C: olm_vocab
    params: SamplingParams,
    sampler: Sampler,       // C: olm_sampler
    n_past: i32,
}
```

- `new(model_path, params)`: Loads model + vocab via C FFI, initializes sampler
- `generate(prompt, max_tokens)`: Tokenizes → eval → sample loop → returns token IDs
- `generate_streaming(prompt, max_tokens, on_token)`: Same but streams via callback
- `vocab()`: Returns reference to the loaded vocabulary for decoding

The old implementation used `QicfExecContext` which only performed a compiler-barrier
read of node data (no real inference). The new implementation calls `olm_model_eval`
for each forward pass.

### 3.4 `orchestrator/src/vocab.rs` — Rust Vocab Wrapper

**New method**: `Vocab::load_from_model(path: &str) -> Option<Self>`

Calls `olm_vocab_load_from_model_file` via FFI. Returns `None` if loading fails.

### 3.5 `orchestrator/src/bin/ollasm.rs` — CLI Updates

- `cmd_run`: Uses `AutoregressiveGenerator` with real model + vocab; decodes output tokens
  via `gen.vocab().decode()`
- `cmd_chat`: Stores separate `chat_vocab` loaded from model for token→text conversion
  during streaming (avoids borrow conflicts with `&mut self`)
- `cmd_tokenize`: Loads vocab from model file, shows tokens and roundtrip
- `cmd_sandwich`: Loads vocab from model for anchor token lookup

## 4. Build Integration

The `build.rs` already compiled `ollasm-model.c` in the C sources list. The Makefile
was updated to include `ollasm-model.c` and `ollasm-bench.c` in the SRCS list.

## 5. Future Work

### 5.1 Direct Quantized Matmul
The C engine currently dequantizes all weights to F32 during model load. Future versions
should call the ASM quantized matmul kernels (`dot_q4_0_avx512.S`, etc.) directly for
CPU inference without dequantization.

### 5.2 GPU Inference via Vulkan
The Vulkan backend has dequant + matmul compute pipelines built but not yet wired
into the inference loop. The `qicf-vk.c` pipelines can be called per-layer to offload
matmul to GPU.

### 5.3 Vocabulary Coverage
The current BPE encoder handles byte-level fallback. For full Unicode support,
a proper UTF-8 byte-level encoding (GPT-2 style pre-tokenizer) should be added.

### 5.4 Model Architecture Auto-Detection
Currently hardcoded for LLaMA architecture. Should detect `general.architecture` KV
and dispatch to appropriate model implementations (Gemma, Qwen, DeepSeek, etc.).
