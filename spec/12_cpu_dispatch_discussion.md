# QICF Spec Part 12: CPU Assembly Kernel Dispatch Ordering Bugs

This document analyzes a performance bug identified in the runtime CPU kernel selection dispatch logic.

## 1. The Dispatch Ordering Bug
In [olm_cpu.c](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/olm_cpu.c#L125):
```c
if (feat & OLM_CPU_FEAT_AVX2) {
    olm_vec_dot_q4_0_q8_0_fn = vec_dot_q4_0_q8_0_avx2;
} else if (feat & OLM_CPU_FEAT_AVX512) {
    olm_vec_dot_q4_0_q8_0_fn = vec_dot_q4_0_q8_0_avx512;
}
```
* **The bug**: Because `AVX2` is checked before `AVX512`, any modern processor supporting AVX-512 will automatically default to the slower AVX2 dot-product routine instead of the AVX-512 routine.

---

## 2. Selected Refinement

We must reverse the check order so that the highest-performance vector extensions are prioritized first:
```c
if (feat & OLM_CPU_FEAT_AVX512) {
    olm_vec_dot_q4_0_q8_0_fn = vec_dot_q4_0_q8_0_avx512;
} else if (feat & OLM_CPU_FEAT_AVX2) {
    olm_vec_dot_q4_0_q8_0_fn = vec_dot_q4_0_q8_0_avx2;
}
```
