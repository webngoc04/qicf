# OLLASM Developer & Contribution Guide

This document outlines the codebase architecture, QICF format details, testing procedures, and code style guidelines for developers contributing to OLLASM.

---

## 1. Codebase Architecture

OLLASM components are modularized by responsibility:

```text
  [Go Plugins] ◄──(gRPC/Protobuf)──► [Rust Orchestrator] ◄──(FFI/unsafe)──► [C Core]
                                                                              │
                                                                       (Assembly/Vulkan)
                                                                              ▼
                                                                        [CPU/GPU Hardware]
```

* **C Core (`src/core`)**: Implements CPU kernel selection, Vulkan compute shaders, custom quantization (Q4_K, Q5_K, Q6_K), and tokenizer/samplers.
* **Rust Orchestrator (`src/orchestrator`)**: Wraps FFI calls, manages generation schedules, and runs the CLI, OpenAI-compatible HTTP, and gRPC endpoints.
* **Go Plugins (`src/plugins`)**: Runs auxiliary services like search engines and facts verification concurrently to avoid latency in the main generation thread.

---

## 2. QICF B-Tree Layout

QICF uses a custom layout designed for fast, zero-copy memory mapping:
* **Header**: Stores basic model info (dimensions, total blocks, context length) and the offset of the B-Tree root.
* **B-Tree Index Nodes**: Index key-value pairs (`tag_hash -> node_id`) providing $O(\log N)$ lookups for specific nodes.
* **Weights & Data Blocks**: Quantized tensors grouped into blocks with domain tags.

When altering the format layout:
1. Update C structs in `src/core/qicf-format.h`.
2. Update the corresponding FFI structs and methods in `src/orchestrator/src/lib.rs`.

---

## 3. Test Suites

Run unit tests to verify stability before committing changes.

### A. Run C Core Tests
Navigate to `src/core` and run make:
```bash
cd ollasm-core/src/core
make test
```
* `test_qicf.c`: Validates file format parsing and B-Tree indexing.
* `test_cow.c`: Tests Copy-on-Write snapshots, writes, checksums, and rollbacks.
* `test_qicf_vk.c`: Tests Vulkan compute dispatching and software BVH traversal.

### B. Run Rust Tests
```bash
cd ollasm-core/src/orchestrator
cargo test
```

---

## 4. Coding & Code Style Standards

* **C Memory Safety**: Always validate pointer parameters and check allocations. Free all resources using the appropriate lifecycle methods (e.g. `olm_free()`, `qicf_free()`).
* **Rust FFI Safety**: Ensure all C-FFI calls are wrapped in safe Rust API interfaces.
* **Git Commits**: Use Conventional Commits formatting (e.g. `feat: ...`, `fix: ...`, `docs: ...`).
