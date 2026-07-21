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

## 4. Quick Start & Installation (Linux Only)

> [!WARNING]
> **Platform Support**: Currently, OLLASM only supports running on **Linux** systems. Windows, macOS, and other platforms are not officially supported yet.

Since the project is in the **v0.2 Beta** phase, it must be compiled from source. Follow these quick steps to build and run OLLASM:

### Prerequisites
Make sure you have installed:
* GCC (C99 compiler)
* Rust Toolchain (1.70.0+)
* Go Compiler (1.20+)
* Vulkan SDK (1.3+)

### Step-by-Step Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/webngoc04/qicf.git
   cd qicf
   ```

2. **Build the C Core library**:
   ```bash
   cd ollasm-core/src/core
   make release
   ```

3. **Build the Go Plugins**:
   ```bash
   cd ../plugins
   go build -buildmode=c-shared -o libollasm_plugins.so verifier.go
   ```

4. **Build the Rust Orchestrator CLI**:
   ```bash
   cd ../orchestrator
   cargo build --release
   ```
   This will output the final `ollasm` executable in `ollasm-core/src/orchestrator/target/release/ollasm`.

5. **Download a model & run**:
   Download a LLaMA-family GGUF model (e.g. `llama-1b.gguf`), place it in the project root directory, and run:
   ```bash
   cd ../../../
   ./ollasm-core/src/orchestrator/target/release/ollasm run --model llama-1b.gguf --prompt "Why is the sky blue?"
   ```

For detailed build configurations, hardware-specific flags, and CLI commands, refer to the **[Build Guide](docs/build.md)** and **[Installation & Usage Guide](docs/install.md)**.

---

## 5. Documentation Guides

We have prepared comprehensive documentation guides:

* **[Release Roadmap](docs/roadmap.md)**: Development phases using the Greek alphabet sequence (Alpha, Beta, Gamma).
* **[Build Guide](docs/build.md)**: Compiler options, CPU assembly kernels, Vulkan SDK setup, and build pipelines.
* **[Installation & Usage](docs/install.md)**: Model loading, CLI reference, HTTP API hosting, and dashboard usage.
* **[Developer Guide](docs/development.md)**: Source directory structure, B-Tree index specifications, and test suites.
* **[CoW Live-Training Guide](TRAINING_GUIDE.md)**: Copy-on-Write dynamic live-tuning and disk persistence pipelines.
* **[Sandwich Generation](docs/sandwich_generation.md)**: Bidirectional ray-cast synthesis in the 3D knowledge grid.
* **[Go MCP Plugins](docs/mcp_go_plugins.md)**: External search consensus and ontology-based fact verification.
* **[Docker Deployment](docs/docker.md)**: Docker containerization for Vulkan GPU acceleration.

---

## 6. Project Directory Structure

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

## 7. Implementation Status & Roadmap

### 📦 Current Status: v0.2 Beta (Experimental)
* **Real GGUF Model Loading & Inference**: Completed ✅ — The C inference engine (`olm_model_load`/`olm_model_eval`) runs real LLaMA-family models from GGUF files. Supports F32 and quantized weight formats with dequantization, RMS norm, RoPE, multi-head attention, SiLU FFN, KV cache, and output projection.
* **Vocabulary Loading from Model**: Completed ✅ — Tokenizer metadata (BPE/SPM tokens, scores, BPE merge ranks, special token IDs) is loaded directly from GGUF model metadata.
* **Autoregressive Generation**: Completed ✅ — Tokenization → model evaluation → sampling → detokenization pipeline is fully wired through the Rust orchestrator, using the C inference engine.
* **SSE / OpenAI-Compatible Streaming**: Completed ✅ (Supports 17 advanced samplers and chat streams).
* **Vulkan GPU Backend**: Completed ✅ (7 compute pipelines: dequant, matmul, BVH build, ray query, attention, backward pass, software fallback).
* **CPU Assembly Kernels**: Completed ✅ (x86 SSE→AMX, ARM NEON→SME, RISC-V RVV — 63+ assembly files).

---

### 🗺️ Roadmap to v0.3 Gamma (Stable / Production Deployable)
The project is currently **not ready for production deployment**. We plan to reach the **v0.3 Gamma** milestone before official deployment. The following tasks are required to get there:

1. **🔒 Extensive Hardware Testing & QA**:
   * Rigorous test suites for x86 AMX, ARM64 SME, and RISC-V RVV execution paths.
   * Stability testing on diverse Vulkan-compatible GPUs.
2. **🔌 Native Quantized GPU Matrix Multiplication**:
   * Wire the native quantized matmul on GPU at the Rust orchestrator level (currently pipeline-ready in Vulkan but relies on CPU dequantization to F32).
3. **📊 Real 3D Weight Layout Validation**:
   * Validate real model weight layout in the QICF 3D spatial knowledge grid (currently GGUF→QICF conversion produces synthetic 3D projections).
4. **⚙️ CI/CD & Automated Benchmarking**:
   * Set up automated pipelines for Vulkan init detection and CPU/memory cycle-accurate benchmarks across targets.

---

## 8. Call for Co-Maintainers & Testers 🤝

As the author, **I currently do not have the time to perform the extensive testing and hardware optimization required to bring this project to the Gamma milestone.**

If you are passionate about local LLMs, systems programming, or GPU kernels, **we need your help to co-maintain and test this project!** We are actively looking for contributors in the following areas:

*   **Testing & QA**: Running inference benchmarks on different CPUs (x86, ARM, RISC-V) and GPUs, submitting bug reports, and writing test cases.
*   **Vulkan Shaders**: Optimizing ray-query bounds checks and GQA attention routing compute shaders (`kernels/glsl/`).
*   **Hardware Kernels**: Optimizing and testing assembly SIMD kernels (`kernels/asm/`) for ARM64 SME or RISC-V RVV.
*   **Rust Orchestrator**: Improving the OpenAI-compatible server performance, sequence batching, and gRPC client connection pooling.

To dive deep into the math, file formats, and architecture details, please refer to our **[Consolidated Technical Specification & Architecture Manual](docs/CONSOLIDATED_SPECIFICATION.md)**.

---

## 9. License

This project is licensed under the **GNU Affero General Public License v3 (AGPLv3)**. Refer to the LICENSE file for details.
