# QICF Specification Directory

To make it easier for AI developers to process and build the project step-by-step, the QICF specification has been split into modular files:

1. **[Part 1: Overview & Architecture](spec/01_overview.md)**: High-level vision, tech stack roles, and folder structures.
2. **[Part 2: File Format & Layout](spec/02_format_layout.md)**: Binary magic bytes, fixed header schema, B-Tree index, and 3D coordinate-based dynamic quantization.
3. **[Part 3: Execution & Vulkan Ray-Tracing](spec/03_execution_vulkan.md)**: Memory-mapping pipeline, 2D-to-3D projection, and hardware ray-query (Vulkan RT) node activations.
4. **[Part 4: CoW & Live-Training](spec/04_cow_training.md)**: Dynamic live-tuning, node-level checksums, and BTRFS-inspired Copy-on-Write rollback structures.
5. **[Part 5: Go Plugins & Verification Engine](spec/05_plugins.md)**: Model Context Protocol (MCP) plugins, multi-source consensus cross-verification, and semantic distillation.
6. **[Part 6: User & Developer Interfaces](spec/06_interfaces.md)**: Rust orchestrator CLI command structures, gRPC, and OpenAI-compatible REST API.
7. **[Part 7: Design Decisions & Implementation Guidelines](spec/07_design_decisions.md)**: Confirmed design decisions for Vulkan fallback, 2D-to-3D projection, Go plugin consensus, bidirectional synthesis, and VRAM management.
8. **[Part 13: CPU Assembly Kernels & Optimizations](spec/13_cpu_assembly_kernels.md)**: Hardware-specific assembly implementations for x86_64, ARM64, and RISC-V, along with dynamic dispatching.
9. **[Part 14: GPU GLSL Compute Shaders & Pipelines](spec/14_gpu_glsl_kernels.md)**: Vulkan SPIR-V compute shader implementation, dynamic dequantization, warp-level matmul, and software BVH fallback.
10. **[Part 15: Autoregressive Generation & SSE Streaming](spec/15_autoregressive_generation_streaming.md)**: Autoregressive token generation loop, temperature/Top-K/Top-P sampling, and SSE streaming API.
11. **[Part 16: Go Verifier Search Integration](spec/16_go_verifier_search_integration.md)**: External search API integration for Tavily, Brave, and Google CSE with text parsing pipeline.
12. **[Part 17: Performance Benchmark Harness](spec/17_performance_benchmark_harness.md)**: CPU/GPU/memory benchmark harness with cycle counters and Vulkan timestamp queries.
10. **[Part 15: Autoregressive Token Generation & SSE Streaming](spec/15_autoregressive_generation_streaming.md)**: Generation loop, logit sampling (greedy/top-k/top-p/temp), and Server-Sent Events (SSE) chat completion API.
11. **[Part 16: Go Verifier External Search API Integration](spec/16_go_verifier_search_integration.md)**: Search API clients (Tavily, Brave, Google CSE) and text parsing pipelines for consensus verification.
12. **[Part 17: Performance Benchmark & Diagnostic Harness](spec/17_performance_benchmark_harness.md)**: Benchmarking CPU ASM (cycles count via rdtsc/cycle) and GPU GLSL kernels (Vulkan timestamps query pools).

## Design & Gap Discussions

These documents trace the historical discussions, gap analyses, and architectural decisions made during development:
- **[Part 8: Vulkan Ray-Traced Activation Architecture & Gaps](spec/discussions/08_vulkan_activation_discussion.md)**
- **[Part 9: DNA/RNA-like Sandwich Generation & Coordinate Mapping Gaps](spec/discussions/09_sandwich_generation_discussion.md)**
- **[Part 10: Go Plugin Consensus & Logical Verification Gaps](spec/discussions/10_plugins_verification_discussion.md)**
- **[Part 11: Copy-on-Write (CoW) Disk Persistence Gaps](spec/discussions/11_cow_disk_discussion.md)**
- **[Part 12: CPU Assembly Kernel Dispatch Ordering Bugs](spec/discussions/12_cpu_dispatch_discussion.md)**

