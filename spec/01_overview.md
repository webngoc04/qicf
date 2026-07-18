# QICF Spec Part 1: Project Overview & Architecture

This document provides a high-level overview of the **ollasm** project and its core design principles.

## Core Vision
Rather than incrementally modifying GGUF, **ollasm** introduces a completely new architecture designed to change the fundamentals of local model operation, solving all inherent limitations and bottlenecks of the GGUF format by supporting non-linear and multi-dimensional execution pathways.

## Technical Stack & Component Roles
To achieve maximum performance, portability, and ultimate control over the execution stack, the project is built completely from scratch with **zero external dependencies**:

- **Assembly (ASM)**: Responsible for direct CPU register communication, data formatting, and SIMD/vector math. 
  - *Integration*: Uses both **inline assembly** (for low-overhead inline register control) and **separate `.s` source files** (compiled and linked conditionally based on target CPU).
  - *Target Architectures*: Cross-platform optimization supporting Intel/AMD x86_64 (AVX-512, AMX), ARM64 (NEON, SVE), and RISC-V (RVV vector extensions).
- **GLSL**: Low-level GPU shader (Vulkan SPIR-V compute/ray-query) and register-level interface.
- **C**: The backbone and core implementation of the QICF format and memory layout. Acts as the stable structural glue for the assembly kernels.
- **Rust**: The orchestrator, binding the various components together (CLI, API, scheduling).
- **Go**: Leverages its agility and concurrency for plugins (e.g., Model Context Protocol (MCP) integrations) and external network access.

## Project Folder Structure
```text
ollasm-core/
├── README.md
├── spec/
│   ├── 01_overview.md
│   ├── 02_format_layout.md
│   ├── 03_execution_vulkan.md
│   ├── 04_cow_training.md
│   ├── 05_plugins.md
│   ├── 06_interfaces.md
│   ├── 07_design_decisions.md
│   ├── 13_cpu_assembly_kernels.md
│   ├── 14_gpu_glsl_kernels.md
│   ├── 15_autoregressive_generation_streaming.md
│   ├── 16_go_verifier_search_integration.md
│   ├── 17_performance_benchmark_harness.md
│   ├── 18_vocabulary_tokenizer.md
│   ├── 19_sampling_system.md
│   ├── 20_grammar_system.md
│   ├── 21_chat_templates.md
│   ├── 22_batch_processing.md
│   └── discussions/
│       ├── 08_vulkan_activation_discussion.md
│       ├── 09_sandwich_generation_discussion.md
│       ├── 10_plugins_verification_discussion.md
│       ├── 11_cow_disk_discussion.md
│       └── 12_cpu_dispatch_discussion.md
└── src/
    ├── core/          # C codebase - foundational format, runtime, tokenizer, sampler, grammar, batch
    │   ├── ollasm-vocab.h/c      # BPE/SPM tokenizer
    │   ├── ollasm-sampler.h/c    # 17 advanced samplers
    │   ├── ollasm-grammar.h/c    # GBNF grammar parser & DFA
    │   ├── ollasm-batch.h/c      # Multi-sequence batch manager
    │   ├── ollasm-types.h        # Quantization block types
    │   ├── ollasm-format.h/c     # OLLM format reader/writer
    │   ├── ollasm-quants.h/c     # Quantization/dequantization
    │   ├── ollasm-tensor.h/c     # Tensor ops & LLM forward ops
    │   ├── olm_cpu.h/c           # CPU dispatch
    │   ├── qicf-format.h/c       # QICF 3D format
    │   ├── qicf-exec.h/c         # Execution engine
    │   ├── qicf-converter.h/c    # GGUF→QICF converter
    │   ├── qicf-vk.h/c           # Vulkan backend
    │   ├── qicf-cow.h/c          # CoW training
    │   └── ollasm-bench.c        # Cycle-accurate benchmarks
    ├── kernels/       # ASM (CPU) & GLSL (GPU) kernels
    ├── orchestrator/  # Rust codebase
    │   └── src/
    │       ├── lib.rs            # Core library: FFI, generators, sampler wrappers
    │       ├── bin/ollasm.rs     # CLI entry point
    │       ├── server.rs         # HTTP server with chat templates
    │       ├── grpc.rs           # gRPC server
    │       ├── bench.rs          # Benchmark harness
    │       ├── vocab.rs          # Tokenizer FFI wrapper
    │       ├── sampler.rs        # Sampler FFI wrapper
    │       ├── grammar.rs        # Grammar FFI wrapper
    │       ├── chat_template.rs  # Built-in chat templates
    │       └── batch.rs          # Batch/sequence FFI wrapper
    └── plugins/       # Go codebase
```
