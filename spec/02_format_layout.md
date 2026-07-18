# QICF Spec Part 2: File Format & Layout Specification

This document details the binary file format, metadata structure, and hierarchical layout of the **QICF (Quantized Interface Container Format)**.

## 1. File Magic Bytes
Every valid QICF file must begin with a 4-byte signature:
- **ASCII**: `QICF`
- **Hex (Little Endian)**: `0x46434951`

## 2. Fixed-Size Global Header
To ensure predictability, fast parsing without heap allocation overhead, and prevent dynamic configuration conflicts, the header is defined as a fixed-size binary struct:

| Offset (Bytes) | Field Name | Data Type | Description |
|---|---|---|---|
| `0 - 3` | `magic` | `char[4]` | Magic bytes signature: must be exactly `QICF`. |
| `4 - 7` | `version` | `uint32_t` | QICF format version. |
| `8 - 263` | `model_name` | `char[256]` | Null-terminated name of the model. |
| `264 - 391` | `author` | `char[128]` | Null-terminated author/organization name. |
| `392 - 399` | `created_at` | `uint64_t` | Unix timestamp of file creation. |
| `400 - 407` | `total_blocks` | `uint64_t` | Total count of medium-level Knowledge Blocks. |
| `408 - 415` | `total_nodes` | `uint64_t` | Total count of small Core Knowledge Nodes. |
| `416 - 419` | `context_len` | `uint32_t` | Maximum context length supported. |
| `420 - 423` | `embed_dim` | `uint32_t` | Vector dimension size of embeddings. |
| `424 - 431` | `algo_flags` | `uint64_t` | Bitmask defining enabled activation and routing algorithms. |
| `432 - 439` | `index_tree_root` | `uint64_t` | Absolute file offset to the root node of the Index Tree. |

## 3. Hierarchical Layout
QICF structures weights in a three-tier hierarchical representation:
1. **Global Model Container (Macro Level)**: Bound by the file limits, containing the global header and global routing tables.
2. **Knowledge Blocks (Medium/Meso Level)**: Large logical units representing specialized concepts. Contains descriptions, semantic attributes, and coordinate boundaries for sub-nodes. At this level, the container defines and groups knowledge into three primary functional domains using metadata tags:
   - **Linguistic/Textual Domain (chữ)**: Governs raw lexical tokens, syntactic mappings, structural formatting rules, and vocabulary metadata.
   - **Cognitive/Knowledge Domain (tri thức)**: Encapsulates factual knowledge, logical structures, and semantic relations. Under this domain, the micro-level weights are organized into spatial clusters based on conceptual proximity. Each Knowledge Block is tagged with domain-specific metadata (e.g., `mathematics`, `history`, `code_synthesis`) to define the precise field of knowledge represented by that cluster.
   - **Emotional/Synthesis Domain (cảm xúc)**: Regulates emotional tones, stylistic execution, processing biases, and creative/adaptive synthesis pathways.
3. **Core Knowledge Nodes (Micro Level)**: Small, deep units containing the actual quantized weights. Indexable via:
   - **Tag**: Semantic hash.
   - **Coordinates**: Spatial 3D coordinates $(x, y, z)$ indicating their position within the hybrid semantic and neural grid space. Under the Cognitive domain, these nodes are grouped into spatial clusters mapped within the parent Knowledge Block's coordinate boundaries.

## 4. Multi-dimensional Quantization & 3D Coordinates
- **Overlapping Clusters**: Nodes representing similar concepts are grouped in 3D clusters that can overlap. They are isolated and organized by their parent Knowledge Blocks.
- **Adaptive Data-Density Quantization**: Weights are not quantized uniformly. The bit-width is dynamic:
  - **High-Density Nodes**: Important or dense semantic nodes are allocated higher precision (8-bit, 16-bit).
  - **Low-Density Nodes**: Sparse or auxiliary nodes are quantized to ultra-low precision (1-bit, 2-bit, or 3-bit) to optimize GPU memory footprint and register speed.

## 5. Tree-Based Dynamic Indexing (B-Tree/Radix Tree)
Instead of a flat offset array, QICF uses a hierarchical Index Tree:
- **Dynamic Leaf Updates**: Tree leaves map tags and coordinates to physical offsets in the file.
- **Atomic Pointer Swapping**: The `index_tree_root` offset in the header is updated atomically to point to the new root node offset after new paths are successfully committed, preventing corruption.
