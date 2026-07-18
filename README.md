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

## Project Structure
The project is structured according to the component responsibilities and execution layers:
```text
.
├── README.md
├── QICF_SPECIFICATION.md
├── spec/              # Modular specifications for developers & coding AIs
│   ├── 01_overview.md
│   ├── 02_format_layout.md
│   ├── 03_execution_vulkan.md
│   ├── 04_cow_training.md
│   ├── 05_plugins.md
│   └── 06_interfaces.md
└── ollasm-core/
    └── src/
        ├── core/          # C codebase - the foundational format & runtime backend
        ├── kernels/       # ASM (CPU register optimizations) & GLSL (GPU shaders)
        ├── orchestrator/  # Rust codebase - the main binder and execution orchestrator
        └── plugins/       # Go codebase - MCP plugins and future extensions
```

## Developer Specifications
To make implementation easy for modular development, the specs are split into separate parts:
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

### Design & Gap Discussions
- **[Part 8: Vulkan Ray-Traced Activation Architecture & Gaps](spec/discussions/08_vulkan_activation_discussion.md)**
- **[Part 9: DNA/RNA-like Sandwich Generation & Coordinate Mapping Gaps](spec/discussions/09_sandwich_generation_discussion.md)**
- **[Part 10: Go Plugin Consensus & Logical Verification Gaps](spec/discussions/10_plugins_verification_discussion.md)**
- **[Part 11: Copy-on-Write (CoW) Disk Persistence Gaps](spec/discussions/11_cow_disk_discussion.md)**
- **[Part 12: CPU Assembly Kernel Dispatch Ordering Bugs](spec/discussions/12_cpu_dispatch_discussion.md)**

## Implementation Status

### Part 15: Autoregressive Generation & SSE Streaming ✅
- Autoregressive generation loop with prompt tokenization, context setup, and iterative forward pass
- Logit sampling: Temperature scaling, Top-K, Top-P (nucleus) sampling
- SSE streaming endpoint at `POST /v1/chat/completions/stream`

### Part 16: Go Verifier Search API Integration ✅
- Unified `SearchProvider` interface with Tavily, Brave, and Google CSE implementations
- Text parsing & distillation pipeline (HTML stripping, keyword filtering, consensus aggregation)
- Environment variable configuration (`OLLASM_SEARCH_PROVIDER`, `TAVILY_API_KEY`, etc.)

### Part 17: Performance Benchmark Harness ✅
- CPU benchmark with hardware cycle counters (rdtsc/cntvct_el0/csrr cycle)
- GPU benchmark scaffolding for Vulkan timestamp queries
- Memory bandwidth diagnostic with sequential read throughput
- `ollasm benchmark --cpu/--gpu/--memory` CLI commands

## License
This project is licensed under the **GNU Affero General Public License v3 (AGPLv3)**. Refer to the LICENSE file for full details.
