# olllasm

A revolutionary model format and runtime design aiming to replace GGUF by completely redesigning how local models are structured and executed.

## Core Vision
Rather than incrementally modifying GGUF, **olllasm** introduces a completely new architecture designed to change the fundamentals of local model operation, solving all inherent limitations and bottlenecks of the GGUF format.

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
ollasm-core/
├── README.md
├── QICF_SPECIFICATION.md
├── spec/              # Modular specifications for developers & coding AIs
│   ├── 01_overview.md
│   ├── 02_format_layout.md
│   ├── 03_execution_vulkan.md
│   ├── 04_cow_training.md
│   ├── 05_plugins.md
│   └── 06_interfaces.md
└── src/
    ├── core/          # C codebase - the foundational format & runtime backend
    ├── kernels/       # ASM (CPU register optimizations) & GLSL (GPU shaders)
    ├── orchestrator/  # Rust codebase - the main binder and execution orchestrator
    └── plugins/       # Go codebase - MCP plugins and future extensions
```

## Developer Specifications
To make implementation easy for modular development, the specs are split into separate parts:
- **[Part 1: Overview & Architecture](file:///home/furina/.openclaw/workspace/ollasm-core/spec/01_overview.md)**
- **[Part 2: File Format & Layout](file:///home/furina/.openclaw/workspace/ollasm-core/spec/02_format_layout.md)**
- **[Part 3: Execution & Vulkan Ray-Tracing](file:///home/furina/.openclaw/workspace/ollasm-core/spec/03_execution_vulkan.md)**
- **[Part 4: Copy-on-Write (CoW) & Live-Training](file:///home/furina/.openclaw/workspace/ollasm-core/spec/04_cow_training.md)**
- **[Part 5: Go Plugins & Verification Engine](file:///home/furina/.openclaw/workspace/ollasm-core/spec/05_plugins.md)**
- **[Part 6: User & Developer Interfaces](file:///home/furina/.openclaw/workspace/ollasm-core/spec/06_interfaces.md)**

## License
This project is licensed under the **GNU Affero General Public License v3 (AGPLv3)**. Refer to the LICENSE file for full details.
