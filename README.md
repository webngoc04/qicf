# ollasm

A revolutionary model format and runtime design aiming to replace GGUF by completely redesigning how local models are structured and executed.

## Core Vision
Rather than incrementally modifying GGUF, **ollasm** introduces a completely new architecture designed to change the fundamentals of local model operation, solving all inherent limitations and bottlenecks of the GGUF format.

## Technical Stack
To achieve maximum performance, portability, and ultimate control over the execution stack, the project is built completely from scratch with **zero external dependencies**:
- **Languages & Component Roles**:
  - **Assembly (ASM)**: Direct CPU register communication and optimization.
  - **GLSL**: Low-level GPU shader and register-level interface.
  - **C**: The backbone and core implementation of the format and runtime.
  - **Rust**: The orchestrator, binding the various components together.
  - **Go**: Leverages its agility and concurrency for plugins (e.g., Model Context Protocol (MCP) integrations) and future extensibility.
- **Design Philosophy**: Pure, hand-written implementations avoiding any external libraries or frameworks.

## Three-Domain Knowledge Architecture
Knowledge Blocks in QICF are tagged with one of three primary functional domains:
- **Linguistic/Textual Domain**: Raw lexical tokens, syntactic mappings, formatting rules, and vocabulary metadata.
- **Cognitive/Knowledge Domain**: Factual knowledge, logical structures, and semantic relations. Micro-level weights are organized into spatial clusters based on conceptual proximity.
- **Emotional/Synthesis Domain**: Emotional tones, stylistic execution, processing biases, and creative/adaptive synthesis pathways.

## Project Structure
```text
.
├── README.md
├── QICF_SPECIFICATION.md
├── spec/              # Modular specifications
│   ├── 01_overview.md .. 22_batch_processing.md
│   └── discussions/
└── ollasm-core/
    └── src/
        ├── core/          # C codebase
        ├── kernels/       # ASM + GLSL
        ├── orchestrator/  # Rust (CLI, API, generation)
        └── plugins/       # Go (MCP, verifier, distiller)
```

## Developer Specifications
- **[Part 1: Overview & Architecture](spec/01_overview.md)**
- **[Part 2: File Format & Layout](spec/02_format_layout.md)**
- **[Part 3: Execution & Vulkan Ray-Tracing](spec/03_execution_vulkan.md)**
- **[Part 4: Copy-on-Write (CoW) & Live-Training](spec/04_cow_training.md)**
- **[Part 5: Go Plugins & Verification Engine](spec/05_plugins.md)**
- **[Part 6: User & Developer Interfaces](spec/06_interfaces.md)**
- **[Part 7: Design Decisions & Implementation Guidelines](spec/07_design_decisions.md)**
- **[Part 13: CPU Assembly Kernels & Optimizations](spec/13_cpu_assembly_kernels.md)**
- **[Part 14: GPU GLSL Compute Shaders & Pipelines](spec/14_gpu_glsl_kernels.md)**
- **[Part 15: Autoregressive Token Generation & SSE Streaming](spec/15_autoregressive_generation_streaming.md)**
- **[Part 16: Go Verifier External Search API Integration](spec/16_go_verifier_search_integration.md)**
- **[Part 17: Performance Benchmark & Diagnostic Harness](spec/17_performance_benchmark_harness.md)**
- **[Part 18: Vocabulary & Tokenizer System](spec/18_vocabulary_tokenizer.md)**
- **[Part 19: Advanced Sampling System](spec/19_sampling_system.md)**
- **[Part 20: GBNF Grammar & Constrained Generation](spec/20_grammar_system.md)**
- **[Part 21: Chat Template System](spec/21_chat_templates.md)**
- **[Part 22: Batch Processing & Sequence Management](spec/22_batch_processing.md)**
- **[Part 24: GGUF-to-QICF Conversion & Live-Training Pipeline](spec/24_gguf_qicf_conversion_training.md)**

### Design & Gap Discussions
- **[Part 8: Vulkan RT Architecture & Gaps](spec/discussions/08_vulkan_activation_discussion.md)**
- **[Part 9: Sandwich Generation & Coordinate Mapping Gaps](spec/discussions/09_sandwich_generation_discussion.md)**
- **[Part 10: Go Plugin Consensus & Verification Gaps](spec/discussions/10_plugins_verification_discussion.md)**
- **[Part 11: CoW Disk Persistence Gaps](spec/discussions/11_cow_disk_discussion.md)**
- **[Part 12: CPU Dispatch Ordering Bugs](spec/discussions/12_cpu_dispatch_discussion.md)**
- **[Part 23: Meso-Level Three-Domain Interaction & Routing Gaps](spec/discussions/23_meso_domains_interaction.md)**


## Implementation Status

### Part 15: Autoregressive Generation & SSE Streaming ✅
- Autoregressive generation loop with prompt tokenization, context setup, and iterative forward pass
- 17 advanced samplers via `ollasm-sampler.c` (C) + FFI (Rust)
- SSE streaming endpoint at `POST /v1/chat/completions/stream`

### Part 16: Go Verifier Search API Integration ✅
- Unified `SearchProvider` interface: Tavily, Brave, Google CSE
- Text parsing & distillation pipeline, env var configuration

### Part 17: Performance Benchmark Harness ✅
- CPU/GPU/memory benchmarks with cycle counters & Vulkan timestamps
- `ollasm benchmark --cpu/--gpu/--memory`

### Part 18-22: New Components ✅
- **Tokenizer**: BPE/SPM with hash-table vocab, encode/decode, byte fallback
- **Sampler**: 17 samplers (mirostat v2, XTC, min-p, typical, penalties, DRY, logit bias, etc.)
- **Grammar**: GBNF parser + DFA compiler for structured generation
- **Chat Templates**: 9 built-in templates (llama3, chatml, mistral, gemma, deepseek, etc.)
- **Batch**: multi-sequence batch/sequence manager for encode/decode

## License
This project is licensed under the **GNU Affero General Public License v3 (AGPLv3)**. Refer to the LICENSE file for full details.
