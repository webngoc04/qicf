# OLLASM: Next-Generation Model Format & Runtime
## Consolidated Technical Specification & Architecture Manual

This document provides a comprehensive, unified technical specification for **OLLASM**, a zero-dependency, multi-language local model format and runtime. It consolidates format layout details (QICF), hardware-specific execution pipelines, Copy-on-Write (CoW) live-training persistence, and developer interfaces.

---

## 1. Architectural Overview

OLLASM is structured to decouple raw model inference, hardware-specific acceleration, and concurrent validation into modular, decoupled domains:

```mermaid
graph TD
    A[Go Plugins / MCP] <-->|gRPC / Protobuf| B[Rust Orchestrator]
    B <-->|unsafe FFI| C[C Inference Core]
    C -->|Handwritten SIMD Assembly| D[CPU Execution]
    C -->|Vulkan SPIR-V Compute Shaders| E[GPU Execution]
```

### Component Roles & Technology Stack
1.  **C Core (`src/core`)**: The mathematical and execution backbone. It handles GGUF model parsing, weight dequantization, multi-threaded CPU inference, Vulkan context management, and tokenizer/sampling math.
2.  **Rust Orchestrator (`src/orchestrator`)**: The safe FFI boundary. It manages generation scheduling, CLI commands, an OpenAI-compatible HTTP streaming server, and gRPC endpoints for verification plugins.
3.  **Go Plugins (`src/plugins`)**: The consensus verification layer. Integrates with search APIs (Tavily, Brave, Google CSE) and provides ontological cross-validation utilizing the Model Context Protocol (MCP).
4.  **Kernels (`src/kernels`)**:
    *   **CPU Assembly**: Handwritten vector-math kernels for x86 (AVX2, AVX-512, AMX), ARM (NEON, SME), and RISC-V (RVV).
    *   **GPU Shaders**: Vulkan SPIR-V compute pipelines executing ray-tracing concept activation, GQA attention routing, and backpropagation training.

---

## 2. QICF (Quantized Interactive Content Format) Specification

OLLASM defines a custom spatial format called **QICF** designed to map neural weights into a 3D coordinate grid representing conceptual semantic groupings.

### 2.1 File Header Layout
The QICF header is a fixed-size binary structure optimized for zero-copy memory-mapping:

| Offset (Bytes) | Type | Field Name | Description |
|---|---|---|---|
| `0 - 3` | `char[4]` | `magic` | Format identifier (`"QICF"`) |
| `4 - 7` | `uint32_t` | `version` | Format version (currently `1`) |
| `8 - 15` | `uint64_t` | `total_blocks` | Total number of Knowledge Blocks |
| `16 - 23` | `uint64_t` | `total_nodes` | Total number of Core Knowledge Nodes |
| `24 - 31` | `uint64_t` | `btree_root` | Byte offset of the B-Tree root node |
| `32 - 39` | `uint64_t` | `context_len` | Maximum supported context size |
| `40 - 47` | `uint64_t` | `embed_dim` | Hidden dimension size ($d_{model}$) |
| `48 - 55` | `uint64_t` | `flags` | Metadata and feature execution flags |

### 2.2 Dynamic Spatial Clustering
In QICF, weight parameters are partitioned into **Knowledge Blocks** representing specific domains. Each block contains a collection of **Core Knowledge Nodes (CKN)** placed in a continuous 3D coordinate space $(x, y, z) \in \mathbb{R}^3$.

Knowledge Blocks are tagged with one of three primary functional domains:
1.  **Linguistic/Textual Domain (`0x01`)**: Lexical tokens, syntax mappings, formatting rules.
2.  **Cognitive/Knowledge Domain (`0x02`)**: Conceptual relationships and semantic weights, grouped spatially based on concept similarity.
3.  **Emotional/Synthesis Domain (`0x03`)**: Bias adjusters, stylistic weights, and adaptive routing vectors.

### 2.3 B-Tree Index Map
To resolve conceptual queries in $O(\log N)$ time, QICF implements a binary-mappable B-Tree mapping a hash of semantic tags (`tag_hash`) directly to physical node IDs (`node_id`). Nodes are read directly from disk via memory-mapping without loading the entire weight structure into RAM.

---

## 3. Quantization Binary Layouts

OLLASM supports three primary quantization modes with layouts matching GGUF standards to facilitate direct GGUF parsing.

### 3.1 Q4_0 Layout
Groups of 32 elements. Each block uses 18 bytes:
*   `d`: 16-bit float scale factor (`olm_half`).
*   `qs`: 16 bytes of 4-bit quantized values (packed as 2 quants per byte).

$$x_i = d \cdot (q_i - 8) \quad \text{where } q_i \in [0, 15]$$

### 3.2 Q8_0 Layout
Groups of 32 elements. Each block uses 34 bytes:
*   `d`: 16-bit float scale factor (`olm_half`).
*   `qs`: 32 bytes of 8-bit signed quantized integers.

$$x_i = d \cdot q_i \quad \text{where } q_i \in [-128, 127]$$

### 3.3 Q6_K Layout
Groups of 256 elements packed in two 128-element chunks. Each block uses 210 bytes:
*   `ql`: 128 bytes storing the lower 4 bits of the quants.
*   `qh`: 64 bytes storing the upper 2 bits of the quants.
*   `scales`: 16 bytes storing 8-bit quantized scales (quantized with 8 bits).
*   `d`: 16-bit float global scale factor (`olm_half`) placed **last** in the struct to match the GGML binary layout.

$$x_i = d \cdot \text{scales}[i/16] \cdot (q_i - 32) \quad \text{where } q_i \in [0, 63]$$

> [!WARNING]
> Prior to version 0.2-beta, `d` was incorrectly defined first in the struct layout, causing a 2-byte offset shift that resulted in NaN values during GGUF loading. The current version enforces `d` as the final field.

---

## 4. Execution Pipelines

### 4.1 CPU Multi-Threaded Inference Core
The C inference pipeline parallelizes tensor operations across a dedicated thread pool synchronizing via POSIX barriers (`pthread_barrier_t`). 

```text
[Main Thread] ──► Init Barrier ──► Work Dispatch Barrier ──► [Worker Threads] (Matrix multiplies)
                                                                 │
[Main Thread] ◄──────────────────◄ Work Complete Barrier ◄───────┘
```

1.  **Work Division**: Operations like Q/K/V projections, Attention Heads, and FFN projections are divided by output rows or heads across worker threads.
2.  **Zero-Mutation Cache**: Each thread has its own memory partition inside the shared scratch buffer, avoiding cross-thread mutable state and atomic locks.

### 4.2 GPU Vulkan Ray-Traced Attention
Rather than computing dense attention matrices, OLLASM projects query activations as search rays into a 3D Bounding Volume Hierarchy (BVH) representing key-value parameters.

```text
Query Head Vector (Q) ──► Projected as Ray ──► Vulkan BVH AABB Sweep ──► Hit Node (CKN) ──► GQA Attention Dot Product
```

*   **Stage 1 (Coarse AABB Sweep)**: Vulkan compute shaders test ray intersections against Axis-Aligned Bounding Boxes (AABBs) to locate active concept clusters.
*   **Stage 2 (Refined Sphere Query)**: If a cluster is hit, sphere-based queries evaluate matching Core Knowledge Nodes.
*   **Stage 3 (GQA Reduction)**: Active nodes execute dot-product query-key matching ($Q \cdot K^T$), apply scale factors, and blend values ($V$) directly in GPU local buffers.

---

## 5. Copy-on-Write (CoW) Live-Training

OLLASM avoids heavy backpropagation through dense layer parameters. Instead, it utilizes **Volumetric Vector Routing** to update model knowledge dynamically.

### 5.1 Volumetric Vector Routing (3D Training)
Training does not modify static weight matrices. Instead, it optimizes the **3D coordinates $(x, y, z)$** of the Core Knowledge Nodes to group related concepts closer in space.

Gradients act as mechanical attraction or repulsion forces:
*   **Attraction**: Conceptual associations are pulled together to minimize routing distance.
*   **Repulsion**: Unrelated or conflicting concepts are pushed apart.

$$\mathbf{F}_{attract} = \alpha \cdot (1 - \cos \theta) \cdot (\mathbf{x}_{target} - \mathbf{x}_{node})$$

### 5.2 Atomic Persistence Protocol
To prevent corruption during training updates, OLLASM utilizes a Copy-on-Write (CoW) snapshot protocol:

1.  **Snapshot**: A lightweight node-level snapshot is created. Changed blocks are written to new sectors on disk rather than overwriting existing weights.
2.  **Verification**: Checksums are computed on updated node clusters.
3.  **Atomic Commit**: The B-Tree root offset is updated atomically. If a write fails, the engine rolls back to the previous B-Tree root offset.

---

## 6. gRPC & Go Verification Plugins (MCP)

To ground model generation, OLLASM implements a factual verification system utilizing the Model Context Protocol (MCP).

```text
[Rust Orchestrator] ──(gRPC/Protobuf)──► [Go Plugin Server] ──► Web APIs (Brave/Tavily)
         ▲                                      │
         └─────────── Factual Consensus ────────┘
```

1.  **Fact Extraction**: The Rust orchestrator extracts claim representations from generation tokens.
2.  **Consensus Query**: Claims are sent via gRPC to the Go plugin server.
3.  **Cross-Verification**: The Go server queries Brave Search, Tavily, and Google CSE to verify assertions.
4.  **Generation Adjustment**: Verified facts are returned to constrain the autoregressive generation loop.
