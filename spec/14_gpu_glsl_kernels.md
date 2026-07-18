# QICF Spec Part 14: GPU GLSL Compute Shaders & Pipelines

This document details the architecture, execution pipeline, and hardware-specific optimizations implemented in the low-level Vulkan GLSL compute shader kernels of the **ollasm** runtime.

---

## 1. Core GPU Shader Execution Framework

To remain completely independent of large, external runtime libraries (like CUDA or ROCm), the GPU acceleration backend of **ollasm** is built directly on Vulkan Compute Shaders.
*   **SPIR-V Compilation**: GLSL source compute shaders are compiled to binary SPIR-V format using `glslc` with optimizations enabled.
*   **Subgroup Cooperative Parallelism**: Shaders utilize modern subgroup extensions (`GL_KHR_shader_subgroup_arithmetic`) to share data across GPU warp/wavefront threads without using slow shared memory barriers.
*   **Zero-Copy Unified Memory**: Shaders read direct memory pointers from mapped host-visible memory pools on APUs/unified architectures, or fall back to high-speed DMA staging transfers.

---

## 2. Quantization & Dequantization Shaders

To minimize GPU memory bandwidth utilization, model weights are kept quantized in VRAM. Shaders dequantize weights on-the-fly during compute loops:

*   **Block-Level Dequantization**: Standardizes block unpacking for K-quant schemes.
    *   *Source Files*:
        *   [dequant_q2_K.comp](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/glsl/dequant_q2_K.comp)
        *   [dequant_q3_K.comp](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/glsl/dequant_q3_K.comp)
        *   [dequant_q5_K.comp](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/glsl/dequant_q5_K.comp)
        *   [dequant_q6_K.comp](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/glsl/dequant_q6_K.comp)
        *   [dequant_q8_K.comp](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/glsl/dequant_q8_K.comp)
*   **Vectorization & Half Precision**: Uses 16-bit float unpacking via the native `unpackHalf2x16` GLSL instruction, processing two weights per thread register lane concurrently.
*   **Fused MatMul-Dequantization**: Fuses the dequantization step directly into the matrix multiplication loop. This prevents allocating huge temporary fp32 buffers in VRAM, eliminating intermediate VRAM read/write operations and fully bypassing the memory bandwidth bottleneck.
    *   *Source File*: [fused_matmul_dequant_q4_0.comp](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/glsl/fused_matmul_dequant_q4_0.comp)

---

## 3. Matrix Multiplication Shaders

Core compute loops optimized to keep GPU arithmetic units at maximum utilization:

*   **Standard Quantized MatMul**: Computes matrix products for specific quantized layout formats:
    *   *Source Files*:
        *   [matmul_q4_1.comp](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/glsl/matmul_q4_1.comp)
        *   [matmul_q4_K.comp](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/glsl/matmul_q4_K.comp)
        *   [matmul_q5_0.comp](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/glsl/matmul_q5_0.comp)
        *   [matmul_q8_0.comp](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/glsl/matmul_q8_0.comp)
*   **Warp-Level Cooperative MatMul**: Tiles the input matrices into 32x32 register sub-blocks. Thread threads within a warp exchange dot product accumulation components using warp shuffle instructions without writing to shared memory, accelerating execution.
    *   *Source File*: [warp_matmul_q4_0.comp](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/glsl/warp_matmul_q4_0.comp)

---

## 4. Software BVH Traversal (Ray-Query Fallback)

Used to perform hardware-independent ray-intersection tests on older/integrated GPUs:

*   **Stack-Based Traversal**: Implements a ray-tracing traversal stack inside local thread memory (limited to 64 entries) to traverse the model's Bounding Volume Hierarchy (BVH) hierarchy.
*   **AABB Ray-Box Intersections**: Implements `intersect_aabb` using the slab method (multiplying bounding corners against inverse ray direction vectors) to determine ray entry and exit.
*   **AABB Ray-Sphere Intersections**: Evaluates closest point of approach (`intersect_sphere`) for active knowledge node boundaries.
*   **Hardware Fallback**: When `VK_KHR_ray_query` is unsupported, the Vulkan driver switches execution routing to this software traversal pipeline.
    *   *Source Files*: [bvh_traverse.comp](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/glsl/bvh_traverse.comp), `bvh_software_traverse.comp`

---

## 5. Softmax & Subgroup Reductions

Accelerating intermediate activations and probability maps:

*   **Subgroup Reductions**: Standard Softmax requires finding the max element and calculating the sum of exponentials across the row. The shader maps these elements directly to subgroup registers, utilizing `subgroupMax` and `subgroupAdd` to perform warp-wide reductions in parallel registers.
*   **Memory Coalescing**: Workgroup sizes are aligned to 32/64 thread lanes (matching hardware warp/wavefront boundaries) to ensure fully coalesced VRAM access.
    *   *Source File*: [subgroup_softmax.comp](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/glsl/subgroup_softmax.comp)
