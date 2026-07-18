# QICF Spec Part 4: Copy-on-Write (CoW) & Live-Training Rollbacks

This document outlines the versioning, backup, and dynamic update protocols that allow **ollasm** to safely perform online training/fine-tuning during inference without corrupting the model.

## 1. Dynamic Live-Training & Micro-Checksums
- **Dynamic Updates**: The model can update weights dynamically at runtime (inference and learning happen concurrently).
- **Localized Validation**: Instead of a global file hash, each Core Knowledge Node contains its own independent checksum. When a node's weights are modified, only its local checksum is re-calculated.

## 2. BTRFS-Inspired Copy-on-Write (CoW)
To prevent corrupting the active model during training ("bricking" the model):
- **Pre-Write Snapshotting**: Before any modification to a Core Knowledge Node occurs, the system creates a lightweight in-memory snapshot of the target node.
- **Physical Allocation**: The updated weights are written to a new offset at the end of the file, leaving the original node's disk structure intact.
- **Atomic Pointer Flipping**: Once the training step completes successfully and passes checksum validation, the B-Tree index pointers and header offsets are atomically updated to reference the new node location on disk.
- **Rollback Mechanism**: If a training loop fails, crashes, or diverges ("bricks"), the orchestrator restores the pre-training snapshot version, ensuring absolute model integrity.
- *Code implementation*: [qicf-cow.c](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-cow.c#L173) (via `qicf_cow_commit_to_disk` and `qicf_cow_rollback`).

## 3. Knowledge Severing & Compaction
When incorrect or conflicting knowledge is identified (e.g., via the Go verifier):
- **Link Severing (Pruning)**: The engine severs links to the incorrect node by updating the B-Tree index pointers and routing table targets, directing activations away from the incorrect node. The node is marked dead/pruned.
- **Density-Based Compaction**: To prevent model bloat during continuous online training, the engine adjusts weight precision using adaptive quantization. More important ("heavier") knowledge is compacted into denser, higher-precision representations, and auxiliary weights are pruned. The physical boundaries of the Knowledge Block (AABB) remain consistent, ensuring the Vulkan BVH does not require resizing or cause VRAM fragmentation.
- *Code implementation*: [qicf-cow.c](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-cow.c#L215) (via `qicf_cow_sever_link` and `qicf_cow_density_compact_node`).

## 4. Logical Conflict Proofing
When the Reasoning Engine identifies a knowledge conflict within the active network, it verifies correctness through a dual-mechanism verification:
1. **Sub-Inference Consistency**: The engine executes a localized sub-inference loop. Using adjacent knowledge nodes as anchors, it tests the logical compatibility of the conflicting node under the current scenario.
2. **Vector Energy Mapping**: The system measures the vector distance and activation energy of the node's connections in the 3D grid. A conflict is mathematically proven if the vector alignment or activation energy falls below the context-compatibility threshold.
- *Code implementation*: [qicf-exec.c](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-exec.c).

