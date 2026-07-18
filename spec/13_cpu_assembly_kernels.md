# QICF Spec Part 13: CPU Assembly Kernels & Optimizations

This document details the architecture, design principles, and hardware-specific optimizations implemented in the native CPU assembly kernels of the **ollasm** runtime.

---

## 1. Core Architecture & Design Principles

To achieve maximum performance and ultimate control over target CPU registers, **ollasm** implements its core compute loops completely from scratch using hand-written assembly language (`.S` files).
*   **Zero Dependencies**: Kernels bypass standard BLAS libraries (e.g., OpenBLAS, MKL) to avoid dynamic library overhead, licensing conflicts, and translation layer latency.
*   **Direct Register Scheduling**: Manual register allocation, instruction pipelining, and loop unrolling are optimized for the execution pipelines of modern processors.
*   **Unified Quantized Format**: All kernels operate directly on quantized representations (like Q4_0 and Q8_0) to minimize CPU cache pressure and memory bus bottlenecks.

---

## 2. x86_64 Intel/AMD Optimizations

The x86_64 backend contains progressive optimization layers from older SIMD instructions to modern matrix accelerators:

### A. Dot Product Kernels
*   **SSE & SSE2**: Baseline SIMD implementations using 128-bit vector registers (`%xmm`). Used for compatibility with legacy systems.
    *   *Source Files*: [dot_q4_0_sse.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/x86/dot_q4_0_sse.S), [dot_q4_0_sse2.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/x86/dot_q4_0_sse2.S)
*   **SSSE3**: Utilizes the byte-shuffling `pshufb` instruction to perform fast Q4 bit-unpacking and nibble sign extensions.
    *   *Source File*: [dot_q4_0_ssse3.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/x86/dot_q4_0_ssse3.S)
*   **AVX & AVX2**: Scaled to 256-bit registers (`%ymm`) with Fused Multiply-Add (`vfmadd231ps`) to execute two operations in a single clock cycle.
    *   *Source File*: [dot_q4_0_avx.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/x86/dot_q4_0_avx.S)
*   **AVX-VNNI & AVX512-VNNI**: Intel Vector Neural Network Instructions. Uses byte-level multiply-accumulate (`vpdpbusd`) to process four 8-bit integers concurrently per lane, accelerating Q4-to-Q8 dot products.
    *   *Source Files*: [dot_q4_0_avxvnni.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/x86/dot_q4_0_avxvnni.S), [dot_q4_0_avx512_vnni.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/x86/dot_q4_0_avx512_vnni.S)
*   **AVX-512 & BF16**: Broadens vector width to 512-bit (`%zmm`). Includes native bfloat16 support (`vdpbf16ps`) to accelerate low-precision floating-point dot products.
    *   *Source Files*: [dot_q4_0_avx512.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/x86/dot_q4_0_avx512.S), [dot_q4_0_avx512_bf16.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/x86/dot_q4_0_avx512_bf16.S)
*   **AMX (Advanced Matrix Extensions)**: Utilizing Intel Sapphire Rapids' matrix tiles (`%tmm0` - `%tmm7`). It loads matrix tiles (`tileloadd`), executes tile dot-products of 8-bit integers (`tdpbssd`), and commits results (`tilestored`), achieving extreme throughput.
    *   *Source File*: [dot_q4_0_amx.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/x86/dot_q4_0_amx.S)

### B. Matrix Multiplication Kernels
*   **AVX2+FMA 16x6 Block**: Splices the output matrix into 16x6 tiles, loading block columns into registers to maximize reuse of cached input vectors.
    *   *Source File*: [matmul_avx2_fma_16x6.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/x86/matmul_avx2_fma_16x6.S)
*   **AVX-512 Fused & FP16**: Performs FP16 matrix operations natively on `%zmm` registers, minimizing memory bandwidth bottleneck.
    *   *Source Files*: [matmul_avx512_fp16.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/x86/matmul_avx512_fp16.S), [matmul_avx512_bf16.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/x86/matmul_avx512_bf16.S)
*   **AMX MatMul**: Coordinates register blocks to multiply large weight tiles concurrently using AMX tiles.
    *   *Source File*: [matmul_amx.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/x86/matmul_amx.S)

---

## 3. ARM64 AArch64 (Apple Silicon / Graviton) Optimizations

Optimized for mobile, desktop, and server class ARM chips:

### A. Neon Dot Product & Quantization
*   **NEON Standard**: Operates on 128-bit `%v` registers using standard vector instructions.
    *   *Source File*: [dot_q8_0_neon.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/arm/dot_q8_0_neon.S), [matmul_q8_0_neon.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/arm/matmul_q8_0_neon.S)
*   **NEON DotProd Extension**: Accelerates operations via the `sdot` (signed dot product) instruction, accumulating four 8-bit elements into a 32-bit vector lane in one step.
    *   *Source File*: [dot_q4_0_neon_dotprod.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/arm/dot_q4_0_neon_dotprod.S), [matmul_neon_dotprod.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/arm/matmul_neon_dotprod.S)

### B. SVE & SME Matrix Optimizations
*   **SVE / SVE2 (Scalable Vector Extension)**: Written with vector-length agnostic (VLA) instructions to adapt dynamically to CPU vector registers (128-bit to 2048-bit).
    *   *Source Files*: [dot_q4_0_sve.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/arm/dot_q4_0_sve.S), [matmul_sve.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/arm/matmul_sve.S), [matmul_sve2.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/arm/matmul_sve2.S)
*   **SME / SME2 (Scalable Matrix Extension)**: Harnesses outer-product compute engines, utilizing matrix tile storage and accumulators to compute large neural network weights.
    *   *Source Files*: [dot_q4_0_sme.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/arm/dot_q4_0_sme.S), [matmul_sme.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/arm/matmul_sme.S), [matmul_sme2.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/arm/matmul_sme2.S)

---

## 4. RISC-V Vector (RVV) Optimizations

Targeted for modern open-standard hardware:

*   **RVV Vector Grouping (LMUL)**: Utilizes register group multipliers (`m4` and `m8`) to combine vector registers, maximizing pipeline fill and preventing memory stalls.
    *   *Source Files*: [dot_q4_0_rvv_m4.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/riscv/dot_q4_0_rvv_m4.S), [dot_q4_0_rvv_m8.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/riscv/dot_q4_0_rvv_m8.S), [matmul_rvv_m4.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/riscv/matmul_rvv_m4.S), [matmul_rvv_m8.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/riscv/matmul_rvv_m8.S)
*   **Zvbb Bit Manipulation**: Speeds up bit-shifting and masking necessary to unpack Q4 4-bit elements into standard registers.
    *   *Source File*: [dot_q4_0_zvbb.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/riscv/dot_q4_0_zvbb.S)
*   **Xsfvcp (SiFive Custom Vector Coprocessor)**: Targets custom accelerator pipelines on specific SiFive processor cores (e.g., Intelligence X280) to maximize matrix speed.
    *   *Source File*: [matmul_xsfvcp.S](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/asm/riscv/matmul_xsfvcp.S)

---

## 5. Dynamic CPU Dispatching & Selection

To ensure the optimal kernel is selected at runtime without compile-time locking:
1.  **Bitmask Feature Flags**: The runtime detects instruction flags (AVX-512, AMX, VNNI, SVE, RVV, etc.) during initialization.
2.  **Priority-Ordered Dispatch Tables**: As detailed in [olm_cpu.c](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/olm_cpu.c#L119), the dispatcher loops through an array sorted from highest performance to baseline, binding the function pointer `olm_matmul_fn` and `olm_vec_dot_q4_0_q8_0_fn` to the highest available acceleration path.
