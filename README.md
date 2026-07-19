# OLLASM: Next-Generation Model Format & Runtime

**OLLASM** is a revolutionary local model format and runtime design that aims to replace GGUF by completely redesigning how local models are structured, quantized, and executed.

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

## 6. Implementation Status

* **Autoregressive Generation & SSE Streaming**: Completed ✅ (Supports 17 advanced samplers and OpenAI-compliant chat streams).
* **Go Verifier Search API Integration**: Completed ✅ (Integrates search consensus with Brave, Tavily, and Google CSE).
* **Performance Benchmark Harness**: Completed ✅ (Enables cycle-accurate CPU/GPU/memory tracking).
* **Live-Training CoW Persistence**: Completed ✅ (Supports snapshots, check-summing, and atomic disk commits).

---

## 7. License

This project is licensed under the **GNU Affero General Public License v3 (AGPLv3)**. Refer to the LICENSE file for details.
