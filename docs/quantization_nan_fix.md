# Q6_K Quantization NaN Fix — User Guide

**Affected version**: v0.2 beta (prior to commit `bdb4944`)  
**Fixed in**: commit `bdb4944` (July 2026)

## What was the problem?

Loading a GGUF model with Q6_K quantized weights produced `NaN` (Not a Number) values during inference. The issue appeared in the attention value (`v`) projection, where activations reached **~50 million** instead of normal values (±10). These huge values caused `softmax` to overflow to `Infinity`, which then collapsed to `NaN`.

```
v0 = 50,075,744 → score = q·k → +Inf → softmax(+) → NaN
```

## What caused it?

The internal function that **stores** quantized Q6_K data (`quantize_row_q6_K_ref`) used a different binary format than the function that **reads** it back (`dequantize_row_q6_K`). Specifically:

1. **Wrong number format**: Values were stored as sign-magnitude but read as biased unsigned, flipping signs and corrupting magnitudes.
2. **Wrong byte order**: Elements were packed in sequential order but read in block-interleaved order, causing the wrong bytes to be read for most elements.
3. **Missing scale normalization**: Per-sub-block scale factors were ignored during quantization, producing values up to 32x too large.

These incompatibilities only affected **newly quantized models** (those created by OLLASM's own quantizer). Models quantized by llama.cpp/GGML were read correctly because the dequantize function matched GGML's format.

## Do I need to do anything?

**If you already have a working GGUF model**: No action needed. The fix only affects the quantizer, not the GGUF loader. Your existing models will continue to work.

**If you quantize models with OLLASM**: Re-quantize any Q6_K models you created with the buggy version. The stored weights are in the wrong format and will produce NaN during inference.

## How to verify the fix

```bash
# Run the roundtrip test to confirm quantize/dequantize are consistent
gcc -O3 -o /tmp/test_q6k /tmp/test_q6k_roundtrip.c -lm
/tmp/test_q6k
# Expected output: ALL TESTS PASSED
```

## Technical details

For developers and AI researchers: see the [full spec document](../spec/27_q6k_quantization_bugfix.md) for a detailed analysis of the binary format incompatibility, the fix implementation, and verification methodology.
