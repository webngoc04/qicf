# QICF Spec Part 17: Performance Benchmark & Diagnostic Harness

This document specifies the design of a performance benchmark and diagnostic test harness inside the C and Rust components of the **ollasm** runtime to evaluate GFLOPS and memory bandwidth.

---

## 1. Diagnostic Harness Architecture

To profile low-level compute code, the harness operates directly on the raw memory structures and registers, isolating the kernels from tokenization or network latency.

```text
+-------------------------------------------------------------+
|                     Rust Diagnostic CLI                     |
+-------------------------------------------------------------+
                               |
                               v
+-------------------------------------------------------------+
|                   C Performance Harness FFI                 |
+-------------------------------------------------------------+
            |                                     |
            v                                     v
+-----------------------+             +-----------------------+
|  CPU Assembly Kernels |             |  GPU GLSL Shaders     |
|   (x86 / ARM / RV)    |             |  (Vulkan Timestamps)  |
+-----------------------+             +-----------------------+
```

---

## 2. CPU Assembly Benchmark & Cycle Profiling

For hand-written assembly kernels (AVX-512, AMX, Neon, SME, RVV), standard system timers are too coarse. The harness uses hardware clock cycle counters:

### A. Cycle Measurement Instructions
*   **x86_64**: `rdtsc` / `rdtscp` (Read Time-Stamp Counter) to get clock cycles.
*   **ARM64**: `mrs <reg>, cntvct_el0` (Read Virtual Timer Counter).
*   **RISC-V**: `csrr <reg>, cycle` (Read Cycle CSR).

### B. Metric Formulas
*   **Execution Time (seconds)**:
    $$\text{Time} = \frac{\text{Cycles}}{\text{CPU Frequency}}$$
*   **Computation Throughput (GFLOPS)**:
    $$\text{GFLOPS} = \frac{2 \times M \times N \times K}{\text{Time} \times 10^9}$$

---

## 3. GPU GLSL Shader Benchmark & Vulkan Timestamps

GPU profiling requires measuring kernel execution times on the device command queue. The harness uses Vulkan timestamp query pools.

### A. Vulkan Timestamp Profiling Steps
1.  **Create Query Pool**: Allocate `VkQueryPool` with type `VK_QUERY_TYPE_TIMESTAMP`.
2.  **Write Pre-Kernel Timestamp**: Issue `vkCmdWriteTimestamp` before dispatching compute shaders.
3.  **Dispatch Shader**: Run the target kernel (e.g., [warp_matmul_q4_0.comp](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/glsl/warp_matmul_q4_0.comp)).
4.  **Write Post-Kernel Timestamp**: Issue `vkCmdWriteTimestamp` immediately after dispatch.
5.  **Retrieve Results**: Retrieve query values using `vkGetQueryPoolResults` after device queue completion.
6.  **Convert to Nanoseconds**:
    $$\text{Time (ns)} = (\text{Post} - \text{Pre}) \times \text{VkPhysicalDeviceProperties.limits.timestampPeriod}$$

---

## 4. Memory Bandwidth Diagnostics

Because QICF uses memory mapping and staging buffers, the harness isolates memory bottlenecks:

*   **Unified Memory (Zero-Copy) Throughput**: Measures direct host memory read speeds by ASM and GLSL shaders.
*   **Device-Local Host-to-Device Copy Speed**: Evaluates staging buffer transfers via high-speed DMA (Direct Memory Access), reporting throughput in **GB/second**:
    $$\text{Throughput} = \frac{\text{Buffer Size (Bytes)}}{\text{Transfer Time (seconds)} \times 10^9}$$

---

## 5. CLI Invocation Interface

The benchmark tools are integrated into the orchestrator CLI (Part 6):
*   `ollasm benchmark --cpu`: Compares AVX-512 vs AVX2, SME vs NEON, etc., displaying a performance leaderboard.
*   `ollasm benchmark --gpu`: Compares standard GLSL matmul vs warp cooperative matmul GFLOPS.
*   `ollasm benchmark --memory`: Analyzes unified memory page access latency.
