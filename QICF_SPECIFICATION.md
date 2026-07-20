# QICF Specification Directory

To make it easier for AI developers to process and build the project step-by-step, the QICF specification has been split into modular files:

1. **[Part 1: Overview & Architecture](spec/01_overview.md)**: High-level vision, tech stack roles, and folder structures.
2. **[Part 2: File Format & Layout](spec/02_format_layout.md)**: Binary magic bytes, fixed header schema, B-Tree index, 3D coordinate-based dynamic quantization, and three-domain knowledge classification (linguistic, cognitive, emotional).
3. **[Part 3: Execution & Vulkan Ray-Tracing](spec/03_execution_vulkan.md)**: Memory-mapping pipeline, 2D-to-3D projection, and hardware ray-query (Vulkan RT) node activations.
4. **[Part 4: CoW & Live-Training](spec/04_cow_training.md)**: Dynamic live-tuning, node-level checksums, and BTRFS-inspired Copy-on-Write rollback structures.
5. **[Part 5: Go Plugins & Verification Engine](spec/05_plugins.md)**: Model Context Protocol (MCP) plugins, multi-source consensus cross-verification, and semantic distillation.
6. **[Part 6: User & Developer Interfaces](spec/06_interfaces.md)**: Rust orchestrator CLI command structures, gRPC, and OpenAI-compatible REST API.
7. **[Part 7: Design Decisions & Implementation Guidelines](spec/07_design_decisions.md)**: Confirmed design decisions for Vulkan fallback, 2D-to-3D projection, Go plugin consensus, bidirectional synthesis, and VRAM management.
8. **[Part 13: CPU Assembly Kernels & Optimizations](spec/13_cpu_assembly_kernels.md)**: Hardware-specific assembly implementations for x86_64, ARM64, and RISC-V, along with dynamic dispatching.
9. **[Part 14: GPU GLSL Compute Shaders & Pipelines](spec/14_gpu_glsl_kernels.md)**: Vulkan SPIR-V compute shader implementation, dynamic dequantization, warp-level matmul, and software BVH fallback.
10. **[Part 15: Autoregressive Generation & SSE Streaming](spec/15_autoregressive_generation_streaming.md)**: Autoregressive token generation loop, advanced sampling pipeline (17 samplers), and SSE streaming API.
11. **[Part 16: Go Verifier Search Integration](spec/16_go_verifier_search_integration.md)**: External search API integration for Tavily, Brave, and Google CSE with text parsing pipeline.
12. **[Part 17: Performance Benchmark Harness](spec/17_performance_benchmark_harness.md)**: CPU/GPU/memory benchmark harness with cycle counters and Vulkan timestamp queries.
13. **[Part 18: Vocabulary & Tokenizer System](spec/18_vocabulary_tokenizer.md)**: BPE/SPM tokenizer with hash-table lookup, encode/decode, byte fallback.
14. **[Part 19: Advanced Sampling System](spec/19_sampling_system.md)**: 17 samplers — mirostat v2, XTC, min-p, typical, penalties, DRY, logit bias, etc.
15. **[Part 20: GBNF Grammar & Constrained Generation](spec/20_grammar_system.md)**: Grammar parser, DFA compiler, token acceptance validation.
16. **[Part 21: Chat Template System](spec/21_chat_templates.md)**: Built-in templates (llama3, chatml, mistral, gemma, deepseek, qwen, phi3, vicuna, llama2).
17. **[Part 22: Batch Processing & Sequence Management](spec/22_batch_processing.md)**: Multi-sequence batch manager for efficient encode/decode.
18. **[Part 24: GGUF-to-QICF Conversion & Live-Training Pipeline](spec/24_gguf_qicf_conversion_training.md)**
19. **[Part 25: Beta Inference Pipeline — Architecture & Implementation](spec/25_beta_inference_pipeline.md)**: Wiring the C inference engine into the Rust orchestrator, vocabulary loading from model, and autoregressive generation.
20. **[Part 26: Multi-Threaded CPU Inference](spec/26_multi_threaded_inference.md)**: Thread pool architecture, parallelization strategy (matmul rows, attention heads, element-wise ops), barrier synchronization, and CLI integration.
21. **[Part 27: Q6_K Quantization Bug Analysis & Fix](spec/27_q6k_quantization_bugfix.md)**: Root-cause analysis of NaN overflow caused by sign-magnitude vs. biased unsigned format incompatibility, and the fix implementation.

## Design & Gap Discussions

These documents trace the historical discussions, gap analyses, and architectural decisions made during development:
- **[Part 8: Vulkan Ray-Traced Activation Architecture & Gaps](spec/discussions/08_vulkan_activation_discussion.md)**
- **[Part 9: DNA/RNA-like Sandwich Generation & Coordinate Mapping Gaps](spec/discussions/09_sandwich_generation_discussion.md)**
- **[Part 10: Go Plugin Consensus & Logical Verification Gaps](spec/discussions/10_plugins_verification_discussion.md)**
- **[Part 11: Copy-on-Write (CoW) Disk Persistence Gaps](spec/discussions/11_cow_disk_discussion.md)**
- **[Part 12: CPU Assembly Kernel Dispatch Ordering Bugs](spec/discussions/12_cpu_dispatch_discussion.md)**
- **[Part 23: Meso-Level Three-Domain Interaction & Routing Gaps](spec/discussions/23_meso_domains_interaction.md)**


