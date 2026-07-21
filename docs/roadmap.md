# 🗺️ OLLASM Release Roadmap (Greek Alphabet Sequence)

This document outlines the development lifecycle of the **OLLASM** project, progressing through milestones structured by the Greek alphabet. Our goal is to transition the runtime from an experimental research project to a robust, production-ready local model engine.

---

```mermaid
graph TD
    Alpha["🔴 Alpha (v0.1) - Done<br>Format Specification & Proof of Concept"] --> Beta["🟡 Beta (v0.2) - Active<br>Integration, FFI & Autoregressive Engine"]
    Beta --> Gamma["🟢 Gamma (v0.3) - Next Milestone<br>Multi-device QA & Stable Public Deploy"]
    Gamma --> Delta["🔵 Delta (v0.4)<br>Advanced Runtimes & Distributed Nodes"]
    Delta --> Epsilon["🟣 Epsilon (v1.0)<br>Production Feature Parity & Ecosystem Maturization"]

    style Alpha fill:#ef4444,stroke:#991b1b,stroke-width:2px,color:#fff
    style Beta fill:#f59e0b,stroke:#92400e,stroke-width:2px,color:#fff
    style Gamma fill:#10b981,stroke:#065f46,stroke-width:2px,color:#fff
    style Delta fill:#3b82f6,stroke:#1e40af,stroke-width:2px,color:#fff
    style Epsilon fill:#8b5cf6,stroke:#5b21b6,stroke-width:2px,color:#fff
```

---

## 🔴 Phase 1: Alpha (v0.1) — Concept & Format Specification (Completed)
*   **Core Objective:** Establish the physical storage, metadata representation, and architectural concepts.
*   **Key Deliverables:**
    *   **QICF Specification:** Documenting the 3-Domain Knowledge Architecture (Linguistic, Cognitive, Emotional).
    *   **Low-level Math & Kernels:** Writing prototype C math structures and assembly SIMD instructions for local inference.
    *   **Vulkan Shader Prototypes:** Initial GLSL compute pipelines compiled to SPIR-V for matrix multiplication.

---

## 🟡 Phase 2: Beta (v0.2) — Integration & Autoregressive Engine (Current)
*   **Core Objective:** Build a functional end-to-end local LLM inference pipeline.
*   **Key Deliverables:**
    *   **Rust-to-C FFI Orchestration:** Connecting the Rust orchestrator CLI and SSE stream server to the underlying C execution engine.
    *   **Model Loading:** Successful loading and execution of real LLaMA-family model weights and tokenizer vocabularies directly from GGUF.
    *   **Autoregressive Pipeline:** End-to-end pipeline (Tokenization → Evaluation → Sampler selection → Detokenization) with support for 17 advanced samplers.
    *   **Go MCP Integration:** Support for Model Context Protocol consensus verifiers (Google, Brave, Tavily).

---

## 🟢 Phase 3: Gamma (v0.3) — Stability & Stable Public Deploy (Target)
*   **Core Objective:** Achieve a rock-solid, production-deployable runtime. **This is our target milestone for official deployment.**
*   **Key Focus Areas (Help Needed):**
    *   **🔌 Native Quantized GPU Compute:** Link Vulkan quantized matmul shaders directly at the Rust orchestrator level (currently relies on CPU-to-F32 dequantization).
    *   **📊 3D Knowledge Validation:** Verify and calibrate real weight layouts projected in the QICF 3D spatial knowledge grid (synthetic projection verification).
    *   **🔒 Rigorous Hardware QA:** Extensive cross-platform testing of Assembly kernels (x86 AMX, ARM64 SME, RISC-V RVV) and Vulkan drivers on various GPU vendors (NVIDIA, AMD, Intel, Apple Silicon).
    *   **⚙️ Benchmark Automation:** Automated CI/CD benchmarking for CPU/memory cycle counts and GPU memory-bandwidth usage.

---

## 🔵 Phase 4: Delta (v0.4) — Scaling & Advanced Features
*   **Core Objective:** Enhance capabilities beyond single-node autoregressive execution.
*   **Planned Features:**
    *   **Ray-Traced Attention optimizations:** High-throughput GPU parallelization.
    *   **Distributed Consensus:** Allowing multiple Go plugins to cooperate across nodes for facts/claims verification.
    *   **Advanced Sandwich Generation Tuning:** Improving bidirectional convergence speed.

---

## 🟣 Phase 5: Epsilon (v1.0) — Feature Parity & Ecosystem Maturity
*   **Core Objective:** Version 1.0 General Availability.
*   **Planned Features:**
    *   Full out-of-the-box feature parity with mainstream local runtimes.
    *   Fully-supported package managers, Rust SDKs, and Docker builds with automatic Vulkan hardware discovery.
