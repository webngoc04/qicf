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
   - **Linguistic/Textual Domain**: Governs raw lexical tokens, syntactic mappings, structural formatting rules, and vocabulary metadata.
   - **Cognitive/Knowledge Domain**: Encapsulates factual knowledge, logical structures, and semantic relations. Under this domain, the micro-level weights are organized into spatial clusters based on conceptual proximity. Each Knowledge Block is tagged with domain-specific metadata (e.g., `mathematics`, `history`, `code_synthesis`) to define the precise field of knowledge represented by that cluster.
   - **Emotional/Synthesis Domain**: Regulates emotional tones, stylistic execution, processing biases, and creative/adaptive synthesis pathways.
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

## 6. Sub-Container Binary Layouts

### 6.1 Knowledge Block Layout (Meso Level - 368 Bytes)
Each Knowledge Block entry is serialized using the following fixed layout:

| Offset (Bytes) | Field Name | Data Type | Description |
| :--- | :--- | :--- | :--- |
| `0 - 63` | `name` | `char[64]` | Null-terminated block name. |
| `64 - 319` | `description` | `char[256]` | Null-terminated description. |
| `320 - 331` | `min_coord` | `int32_t[3]` | Axis-Aligned Bounding Box (AABB) minimum coordinates $(x, y, z)$. |
| `332 - 343` | `max_coord` | `int32_t[3]` | AABB maximum coordinates $(x, y, z)$. |
| `344 - 351` | `tag_hash` | `uint64_t` | Tag namespace hash, where the highest 2 bits (bits 62-63) represent the domain type (0 = Linguistic, 1 = Cognitive, 2 = Emotional). |
| `352 - 359` | `first_node_id` | `uint64_t` | ID of the first nested Core Knowledge Node. |
| `360 - 367` | `node_count` | `uint64_t` | Total count of nested Core Knowledge Nodes. |

### 6.2 Core Knowledge Node Layout (Micro Level - 80 Bytes)
Each Core Knowledge Node holds metadata and reference offsets for weight matrices:

| Offset (Bytes) | Field Name | Data Type | Description |
| :--- | :--- | :--- | :--- |
| `0 - 11` | `coord` | `int32_t[3]` | Spatial coordinate position $(x, y, z)$ within the block. |
| `12 - 19` | `tag_hash` | `uint64_t` | Micro-level tag hash for key lookup. |
| `20 - 23` | `quant_type` | `uint32_t` | Quantization algorithm type (e.g. F16, Q8_0, Q4_0). |
| `24 - 27` | `n_dims` | `uint32_t` | Number of dimensions (up to 4). |
| `28 - 31` | `checksum` | `uint32_t` | Localized micro-checksum of weight data. |
| `32 - 63` | `dims` | `int64_t[4]` | Dimensions sizes (padded with zeros). |
| `64 - 71` | `data_offset` | `uint64_t` | Absolute file offset to the raw weight block. |
| `72 - 79` | `data_size` | `uint64_t` | Size in bytes of the raw weight block. |

### 6.3 Index Tree Node Layout (B-Tree Order 16 - 384 Bytes)
B-Tree structure facilitating $O(\log N)$ coordinate/tag searches:

| Offset (Bytes) | Field Name | Data Type | Description |
| :--- | :--- | :--- | :--- |
| `0 - 7` | `is_leaf` | `uint64_t` | Boolean flag (1 = Leaf node, 0 = Internal node). |
| `8 - 15` | `key_count` | `uint64_t` | Current number of active keys in the node. |
| `16 - 135` | `keys` | `uint64_t[15]` | Array of search keys (tag or coordinate hashes). |
| `136 - 255` | `values` | `uint64_t[15]` | Array of values (node/block IDs for leaves; child offsets for internals). |
| `256 - 383` | `children` | `uint64_t[16]` | Child node offsets in the file (only for internal nodes). |

