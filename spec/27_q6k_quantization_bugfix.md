# Part 27: Q6_K Quantization Bugfix — NaN Overflow & Storage Format Incompatibility

## Status: Fixed in commit `bdb4944`

## 1. Symptom

During inference, the value (`v`) projection produced activations of ~50 million (`v0=50075744.0`), immediately followed by `NaN` propagation across all attention heads (`h=0` through `h=31`). The root path:

```
matmul_f32(wv, attn_normed) → v[0] = 50,075,744  (should be ~±10)
  → q·k attention scoring → scores up to ~1e15
  → softmax(score) → exp(1e15) = +Inf → NaN = Inf/Inf
```

## 2. Root Cause

The `quantize_row_q6_K_ref` function stored 6-bit values in a **sign-magnitude** encoding with **linear element ordering**, while the `dequantize_row_q6_K` function (textually matching the GGML reference) read them as **biased unsigned** with **chunk-ordered packing** (128-element groups). These two representations are **binary incompatible** at two independent levels:

### 2.1 Encoding: Sign-Magnitude vs. Biased Unsigned

| Aspect | Quantize (buggy) | Dequantize (GGML) |
|---|---|---|
| Value range | `q ∈ [-32, 31]` | `q ∈ [-32, 31]` |
| Storage | sign-magnitude: `abs_q` in lower 5 bits, `sign` in bit 5 | biased unsigned: `q + 32` stored as 6-bit `[0, 63]` |
| Example: `q = 30` | `ql=14(0b01110)`, `qh=0b01` → raw 6-bit = `0b011110 = 30` → dequant reads `(30) - 32 = -2` ❌ | `(30+32)=62` → `62-32 = 30` ✅ |
| Example: `q = -30` | `ql=14(0b01110)`, `qh=0b11` → raw 6-bit = `0b111110 = 62` → dequant reads `62-32 = 30` ❌ | `(-30+32)=2` → `2-32 = -30` ✅ |

The dequantize function subtracts 32 from the 6-bit value to recover a signed integer. When the quantize stores sign-magnitude, this operation produces **wrong magnitude and wrong sign simultaneously**.

### 2.2 Packing: Linear vs. Chunk-Ordered

| Aspect | Quantize (buggy) | Dequantize (GGML) |
|---|---|---|
| Element `p` lower nibble → | `ql[p/2]` nibble `(p%2)` | `ql[p/2]` nibble `(p%2)` |
| Element `p` upper 2 bits → | `qh[p/4]` field `(p%4)` | `qh[p/4]` field `(p%4)` |
| Read pattern | Sequential: `for p in 0..256` | Chunked: 2 chunks of 128 elements, each chunk reads 32 iterations producing 4 outputs each |

The dequantize processes data in **128-element chunks**. Within each chunk, iteration `l` reads `ql[l]`, `ql[l+32]`, `qh[l]` and produces 4 outputs at positions `l`, `l+32`, `l+64`, `l+96`. The buggy quantize wrote to `ql[p/2]` linearly, so the dequantize read the wrong bytes for most elements (except the first few).

### 2.3 Scale Handling

The buggy quantize stored scales in `scales[16]` but did not use them for value quantization (`q = round(x / d)` instead of `q = round(x / (d * scales[j]))`). The dequantize correctly applies scales as `d * sc[is] * q`. Without scale normalization, reconstructed values were up to 32x too large for sub-blocks with small amplitudes.

## 3. Fix Applied

### 3.1 Quantize Function Rewrite

The `quantize_row_q6_K_ref` function in `ollasm-core/src/core/ollasm-quants.c:578` was rewritten to match GGML's storage format:

```c
// Before (buggy): sign-magnitude + linear
int abs_q = q < 0 ? -q : q;
int sign = q < 0 ? 1 : 0;
int bit = j*16 + l;
y[i].ql[bit/2] |= (abs_q & 0xF) << (4*(bit%2));
if (abs_q >> 4) y[i].qh[bit/4] |= (1 << (2*(bit%4)));
if (sign) y[i].qh[bit/4] |= (2 << (2*(bit%4)));

// After (correct): biased unsigned + chunk-ordered
uint8_t L[OLM_QK_K];
// ... quantize to L[] as biased unsigned ...
for (int j = 0; j < OLM_QK_K; j += 128) {
    for (int l = 0; l < 32; ++l) {
        uint8_t q1 = L[j + l +  0] & 0xF;
        uint8_t q2 = L[j + l + 32] & 0xF;
        uint8_t q3 = L[j + l + 64] & 0xF;
        uint8_t q4 = L[j + l + 96] & 0xF;
        ql[l+ 0] = q1 | (q3 << 4);
        ql[l+32] = q2 | (q4 << 4);
        qh[l] = (L[j + l +  0] >> 4) |
                ((L[j + l + 32] >> 4) << 2) |
                ((L[j + l + 64] >> 4) << 4) |
                ((L[j + l + 96] >> 4) << 6);
    }
}
```

Key changes:
1. **Value encoding**: Changed from sign-magnitude (`abs_q` + sign bit) to biased unsigned (`q + 32`)
2. **Packing order**: Changed from linear (`ql[p/2]`) to chunk-ordered (128-element groups with `ql[l]`, `ql[l+32]`, `qh[l]`)
3. **Scale normalization**: `q = round(x / (d * scales[j]))` instead of `q = round(x / d)`, using per-sub-block scale factor `d * scales[j]`

### 3.2 Scale Computation Fix

The global scale `d` and per-sub-block scales `scales[j]` are now computed as:

```
max_scale = max(sub_amax[j] / 32 for j in 0..16)
d = max_scale / 127
scales[j] = round(127 * sub_amax[j] / (32 * max_scale))
```

Such that `d * scales[j] ≈ sub_amax[j] / 32`, ensuring the 6-bit quantized value `q ∈ [-32, 31]` covers the full range of sub-block `j`.

## 4. Verification

A standalone roundtrip test (`/tmp/test_q6k_roundtrip.c`) was compiled and run with:
- 100 random trials with per-sub-block varying scales
- Ramp test (sequential 0.1-step values)
- Large variation test (sub-block 0 = 500, sub-block 1 = 0.001)

Results: **all tests passed**, max reconstruction error within expected quantization bounds, zero NaN or Inf.

## 5. Files Changed

| File | Change |
|---|---|
| `ollasm-core/src/core/ollasm-quants.c` | Rewrite `quantize_row_q6_K_ref`; dequantize already correct |
| `ollasm-core/src/core/ollasm-model.c` | Multi-threaded inference pipeline, debug traces |
| `ollasm-core/src/core/ollasm-model.h` | Thread pool structs, rope params |
| `ollasm-core/src/core/ollasm-types.h` | Model struct fields |
| `ollasm-core/src/core/ollasm-vocab.c` | Vocabulary loading improvements |
| `ollasm-core/src/orchestrator/src/lib.rs` | Rust inference bindings |
