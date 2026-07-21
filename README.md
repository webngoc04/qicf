# OLLASM: Next-Generation Model Format & Runtime

**OLLASM** is a next-generation local model format and runtime that aims to provide an alternative to GGUF by redesigning how local models are structured, quantized, and executed.

---

## 1. Core Vision

Rather than incrementally modifying GGUF, **OLLASM** introduces a completely new architecture designed to change the fundamentals of local model operation. It resolves inherent performance bottlenecks in the GGUF format by supporting non-linear and multi-dimensional execution pathways.

---

## 2. Technical Stack & Component Roles

To achieve maximum performance, portability, and ultimate control over the execution stack, the project is built completely from scratch with **zero external dependencies**:

* **Assembly (ASM)**: Direct CPU register communication and SIMD/vector math optimizations.
* **GLSL**: Low-level GPU shader (Vulkan SPIR-V compute/ray-query) execution.
* **C**: The backbone and core implementation of the QICF format and physical memory layout.
* **Rust**: The orchestrator, wrapping the FFI boundary, handling APIs, and managing generation schedules.
* **Go**: Leverages its concurrency and agility for external verification plugins and Model Context Protocol (MCP) integrations.

---

## 3. Three-Domain Knowledge Architecture

Knowledge Blocks in QICF are tagged with one of three primary functional domains:

1. **Linguistic/Textual Domain**: Raw lexical tokens, syntactic mappings, formatting rules, and vocabulary metadata.
2. **Cognitive/Knowledge Domain**: Factual knowledge, logical structures, and semantic relations. Micro-level weights are organized into spatial clusters based on conceptual proximity.
3. **Emotional/Synthesis Domain**: Emotional tones, stylistic execution, processing biases, and creative/adaptive synthesis pathways.

---

## 4. Documentation Guides

We have prepared comprehensive documentation guides:

* **[Build Guide](docs/build.md)**: Compiler options, CPU assembly kernels, Vulkan SDK setup, and build pipelines.
* **[Installation & Usage](docs/install.md)**: Model loading, CLI reference, HTTP API hosting, and dashboard usage.
* **[Developer Guide](docs/development.md)**: Source directory structure, B-Tree index specifications, and test suites.
* **[CoW Live-Training Guide](TRAINING_GUIDE.md)**: Copy-on-Write dynamic live-tuning and disk persistence pipelines.
* **[Sandwich Generation](docs/sandwich_generation.md)**: Bidirectional ray-cast synthesis in the 3D knowledge grid.
* **[Go MCP Plugins](docs/mcp_go_plugins.md)**: External search consensus and ontology-based fact verification.
* **[Docker Deployment](docs/docker.md)**: Docker containerization for Vulkan GPU acceleration.

---

## 5. Project Directory Structure

```text
.
├── README.md                 # Project overview and entry point (English)
├── QICF_SPECIFICATION.md     # QICF format specification
├── TRAINING_GUIDE.md         # CoW training guide
├── dashboard.py              # Interactive Python training dashboard
├── docs/                     # Detailed English documentation guides
│   ├── build.md
│   ├── install.md
│   ├── development.md
│   ├── sandwich_generation.md
│   ├── mcp_go_plugins.md
│   └── docker.md
├── spec/                     # Technical specifications (English)
└── ollasm-core/
    └── src/
        ├── core/             # C codebase (Format, math, tensor operations, sampler)
        ├── kernels/          # CPU Assembly & GPU GLSL compute shaders
        ├── orchestrator/     # Rust codebase (CLI, API server, FFI)
        └── plugins/          # Go codebase (MCP verifier, search providers)
```

---

## 6. Implementation Status — Beta

### Core Inference Pipeline (New in v0.2)
* **Real GGUF Model Loading & Inference**: Completed ✅ — The C inference engine (`olm_model_load`/`olm_model_eval`) runs real LLaMA-family models from GGUF files. Supports F32 and quantized weight formats with dequantization, RMS norm, RoPE, multi-head attention, SiLU FFN, KV cache, and output projection.
* **Vocabulary Loading from Model**: Completed ✅ — Tokenizer metadata (BPE/SPM tokens, scores, BPE merge ranks, special token IDs) is loaded directly from GGUF model metadata. Supports both `<0x%02X>` and raw byte token conventions.
* **Autoregressive Generation**: Completed ✅ — Tokenization → model evaluation → sampling → detokenization pipeline is fully wired through the Rust orchestrator, using the C inference engine.
* **SSE / OpenAI-Compatible Streaming**: Completed ✅ (Supports 17 advanced samplers and chat streams).

### Existing Infrastructure
* **Go Verifier & MCP Plugin System**: Completed ✅ (Integrates search consensus with Brave, Tavily, and Google CSE).
* **QICF 3D Format**: Completed ✅ (Custom 3D spatial-knowledge format with B-Tree indexing, three-domain architecture).
* **Vulkan GPU Backend**: Completed ✅ (7 compute pipelines: dequant, matmul, BVH build, ray query, attention, backward pass, software fallback).
* **CPU Assembly Kernels**: Completed ✅ (x86 SSE→AMX, ARM NEON→SME, RISC-V RVV — 63+ assembly files).
* **Performance Benchmark Harness**: Completed ✅ (CPU/memory cycle-accurate benchmarks; GPU Vulkan init detection).
* **Live-Training CoW Persistence**: Completed ✅ (Snapshot, checksum, atomic disk commit, rollback, density compaction).

### Known Limitations (pre-1.0)
* GGUF→QICF conversion produces synthetic 3D projections; real model weight layout in QICF space is not yet validated for inference.
* Quantized inference relies on CPU dequantization to F32; native quantized matmul on GPU is pipeline-ready but not yet wired at the orchestrator level.
* GPU benchmark reports Vulkan device capability but does not yet run compute dispatch timing.

---

## 7. Call for Contributors 🤝

**OLLASM** is an ambitious research project aiming to challenge GGUF and traditional layer-based local inference. As the core maintainer, I have **limited time** to dedicate to this project, and the community's help is highly welcome!

We are actively seeking contributions in the following areas:
*   **Hardware Kernels**: Writing and optimizing assembly SIMD kernels (`kernels/asm/`) for ARM64 SME or RISC-V RVV.
*   **Vulkan Shaders**: Optimizing ray-query bounds checks and GQA attention routing compute shaders (`kernels/glsl/`).
*   **Rust Orchestrator**: Improving the OpenAI-compatible server performance, sequence batching, and gRPC client connection pooling.
*   **Go MCP Plugins**: Adding more search consensus providers and ontology-based fact checkers.

To dive deep into the math, file formats, and architecture details, please refer to our **[Consolidated Technical Specification & Architecture Manual](docs/CONSOLIDATED_SPECIFICATION.md)**.

---

## 8. License

This project is licensed under the **GNU Affero General Public License v3 (AGPLv3)**. Refer to the LICENSE file for details.
