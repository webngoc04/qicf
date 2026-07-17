# QICF Spec Part 1: Project Overview & Architecture

This document provides a high-level overview of the **olllasm** project and its core design principles.

## Core Vision
Rather than incrementally modifying GGUF, **olllasm** introduces a completely new architecture designed to change the fundamentals of local model operation, solving all inherent limitations and bottlenecks of the GGUF format by supporting non-linear and multi-dimensional execution pathways.

## Technical Stack & Component Roles
To achieve maximum performance, portability, and ultimate control over the execution stack, the project is built completely from scratch with **zero external dependencies**:

- **Assembly (ASM)**: Direct CPU register communication and optimization.
- **GLSL**: Low-level GPU shader (Vulkan SPIR-V compute/ray-query) and register-level interface.
- **C**: The backbone and core implementation of the QICF format and memory layout.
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
│   └── 06_interfaces.md
└── src/
    ├── core/          # C codebase - the foundational format & runtime backend
    ├── kernels/       # ASM (CPU register optimizations) & GLSL (GPU shaders)
    ├── orchestrator/  # Rust codebase - the main binder and execution orchestrator
    └── plugins/       # Go codebase - MCP plugins and future extensions
```
