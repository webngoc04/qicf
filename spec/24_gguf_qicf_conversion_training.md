# QICF Spec Part 24: GGUF-to-QICF Conversion & Live-Training Pipeline

This document defines the mathematical, architectural, and procedural specification for converting flat model weights (such as GGUF) into the 3D-structured QICF format, and executing real-time, online live-training loops using a Copy-on-Write (CoW) rollback mechanism.

---

## 1. Architectural Differences: GGUF vs QICF

Traditional formats like **GGUF** store model parameters as flat, sequential tensor matrices mapped to static layer indices. While this is simple for standard feed-forward execution, it limits dynamic runtime optimizations like sparse routing, localized updates, and real-time learning.

**QICF (Ontological Language Learning and Semantic Modeling Format)** restructures model parameters into a hierarchical, spatial coordinate system:
- **Knowledge Blocks (Meso Level)**: Segmented clusters representing coherent knowledge concepts. Each block is mapped to a 3D Axis-Aligned Bounding Box (AABB) inside a Vulkan Bounding Volume Hierarchy (BVH).
- **Core Knowledge Nodes (Micro Level)**: High-density weight matrices positioned inside the blocks. They represent quantized parameter kernels activated by intersection rays.

---

## 2. GGUF-to-QICF Compilation & Projection

The conversion pipeline maps flat 2D tensors into a 3D semantic coordinate space $(x, y, z)$. This process is implemented in [qicf-converter.c](../ollasm-core/src/core/qicf-converter.c).

```mermaid
graph TD
    A[GGUF Flat Tensors] --> B[Clustering & Spatial Mapping]
    B --> C[Density & Quantization Selection]
    C --> D[BVH AABB Generation]
    D --> E[Write to QICF File]
```

### 2.1 Coordinate Projection Methods
When converting 2D row/column matrices, the compiler maps them to 3D grid space via `qicf_conv_project_2d_to_3d` using one of three projection methods:

1. **Linear Projection (`QICF_CONV_PROJ_LINEAR`)**:
   Linearly distributes the grid indexes based on row/column counts and the overall `grid_scale`:
   $$z = \text{map\_dimension}(r + c, \text{num\_clusters\_row} + \text{num\_clusters\_col}, \text{grid\_scale}, 0)$$

2. **Semantic Hashing (`QICF_CONV_PROJ_SEMANTIC_HASH`)**:
   Utilizes an XXH32 hash function to distribute neurons evenly across the Z-axis, preventing clustering bottlenecks:
   $$z = \text{xxh32\_hash}(\text{row\_start} \oplus \text{col\_start}) \pmod{\text{grid\_scale}}$$

3. **Density-Adaptive Projection (`QICF_CONV_PROJ_DENSITY_ADAPTIVE`)**:
   Projects block coordinates based on structural parameters, scaling spatial distribution dynamically.

### 2.2 K-Means Knowledge Clustering
For advanced ontological mapping, the converter uses a multi-dimensional K-Means clustering algorithm (`qicf_conv_project_kmeans`) to group neurons based on activation frequency and spatial semantic proximity:
- Weights are mapped into high-dimensional points.
- Neurons are iteratively clustered into $k$ groups.
- Cluster centroids determine the coordinates $(x, y, z)$ of the resulting Knowledge Blocks.

### 2.3 Adaptive Quantization & Bit-Width Selection
To maximize VRAM efficiency, the converter computes the density of each weight cluster (`qicf_conv_compute_density`) using its mean absolute value ($\mu$) and standard deviation ($\sigma$):
- **High-density clusters** (large variance and weight magnitude) contain critical parameters and are assigned high precision.
- **Low-density clusters** (sparse weights) are quantized to lower bit-widths.

The bit-width selection is defined by `qicf_conv_select_bit_width` based on density thresholds:

| Weight Density | Bit-Width Assigned | Quantization Type |
| :--- | :--- | :--- |
| $\ge 0.8$ | 16-bit | F16 / Q8_0 |
| $\ge 0.5$ | 8-bit | Q8_0 |
| $\ge 0.3$ | 4-bit | Q4_0 |
| $\ge 0.1$ | 2-bit | Q2_K |
| $< 0.1$ | 1-bit | Q1_K (Binary weights) |

### 2.4 Meso Domain Tag Encoding
To optimize Meso domain categorization (Linguistic, Cognitive, Emotional) without overhead, the domain type is encoded directly into the highest two bits (bits 62-63) of the Block's 64-bit `tag_hash` field using the helper function `qicf_tag_with_domain`:
- **Bits 62-63 value `0`**: `QICF_DOMAIN_LINGUISTIC` (Linguistic/Textual Domain)
- **Bits 62-63 value `1`**: `QICF_DOMAIN_COGNITIVE` (Cognitive/Knowledge Domain)
- **Bits 62-63 value `2`**: `QICF_DOMAIN_EMOTIONAL` (Emotional/Synthesis Domain)

These bits are extracted using the inline decoder function `qicf_domain_from_tag`.

---

## 3. Live-Training & Copy-on-Write (CoW) Persistence

Unlike traditional static weights, QICF supports concurrent online training and inference. To prevent model corruption ("bricking") during live training, the runtime implements a BTRFS-inspired Copy-on-Write system in [qicf-cow.c](../ollasm-core/src/core/qicf-cow.c).

```mermaid
sequenceDiagram
    participant User
    participant Orchestrator
    participant NodeMemory
    participant Disk

    User->>Orchestrator: Start Training Step
    Orchestrator->>NodeMemory: Snapshot Node (in-memory)
    Orchestrator->>NodeMemory: Write training updates
    Orchestrator->>Orchestrator: Calculate Local Checksum
    alt Checksum Valid
        Orchestrator->>Disk: Write new weights to end of file
        Orchestrator->>Orchestrator: Atomic Pointer Flip (B-Tree index)
        Orchestrator->>User: Step Complete (Success)
    else Checksum Invalid
        Orchestrator->>NodeMemory: Rollback from snapshot
        Orchestrator->>User: Step Failed (Rollback triggered)
    end
```

### 3.1 Localized Validation (Micro-Checksums)
Instead of verifying the integrity of the entire model file, each Core Knowledge Node carries its own independent checksum:
- Seeded with `QICF_NODE_CHECKSUM_SEED = 0xBADC0FFE`.
- Computed via `qicf_node_checksum` over node-specific weight buffers.
- During updates, only the modified node's checksum is recalculated and compared.

### 3.2 Pre-Write Snapshotting & Atomic Commit
1. **Snapshotting**: The training context caches the active state of target nodes using `snapshot_node`.
2. **CoW Disk Write**: New weight tensors are appended to a new physical offset in the model file, leaving the original data block untouched.
3. **Atomic Commit**: If the training step passes validation, the B-Tree pointers (`index_tree_root` in [qicf-format.h](../ollasm-core/src/core/qicf-format.h)) are atomically updated to reference the new file offset.
4. **Rollback**: On failure, the orchestrator restores pointers to the snapshot offsets.

---

## 4. Logical Verification & Go Consensus

Continuous live training can lead to logical conflicts or hallucinated facts. The runtime guards against this through the Go-based verification engine in [verifier.go](../ollasm-core/src/plugins/verifier.go) and [distiller.go](../ollasm-core/src/plugins/distiller.go).

### 4.1 Knowledge Verification Pipeline
1. **Fact Checking**: The Go plugin queries external search APIs (Tavily, Google, Brave) using `search.go` to cross-validate updated node relationships.
2. **Conflict Proofing**: If logical contradictions are found:
   - **Link Severing**: The B-Tree routing pointer is updated to bypass the conflicting node.
   - **Density Compaction**: Weights are compressed to lower bit-widths, freeing memory space and routing priority.

---

## 5. Developer Guide: CLI Commands

The Rust orchestrator CLI compiles models and triggers training loops:

### 5.1 Compiling GGUF to QICF
Converts a flat GGUF file into the spatial QICF format:
```bash
ollasm compile --input model.gguf --output model.qicf --grid_scale 1000
```
- `--input`: Path to the source GGUF model.
- `--output`: Output destination (defaults to `.qicf` extension).
- `--grid_scale`: Scale factor for 3D coordinate distribution (default: `1000`).

### 5.2 Live-Training Loop
Runs a live-tuning iteration over an active QICF model:
```bash
ollasm train --model model.qicf --data training_corpus.txt --steps 100
```
- `--model`: Path to the target QICF model to tune.
- `--data`: Text file containing training corpus or updates.
- `--steps`: Number of CoW update steps to perform.
