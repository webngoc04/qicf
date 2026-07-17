# QICF Spec Part 4: Copy-on-Write (CoW) & Live-Training Rollbacks

This document outlines the versioning, backup, and dynamic update protocols that allow **olllasm** to safely perform online training/fine-tuning during inference without corrupting the model.

## 1. Dynamic Live-Training & Micro-Checksums
- **Dynamic Updates**: The model can update weights dynamically at runtime (inference and learning happen concurrently).
- **Localized Validation**: Instead of a global file hash, each Core Knowledge Node contains its own independent checksum. When a node's weights are modified, only its local checksum is re-calculated.

## 2. BTRFS-Inspired Copy-on-Write (CoW)
To prevent corrupting the active model during training ("bricking" the model):
- **Pre-Write Snapshotting**: Before any modification to a Core Knowledge Node occurs, the system creates a lightweight snapshot of the target node.
- **Physical Allocation**: The updated weights are written to a new offset in the file, leaving the original node intact.
- **Atomic Pointer Flipping**: Once the training step completes successfully and passes checksum validation, the index table pointers are atomically flipped to reference the new node location.
- **Rollback Mechanism**: If a training loop fails, crashes, or diverges ("bricks"), the orchestrator performs an instantaneous rollback to the pre-training snapshot version, ensuring absolute model integrity.

## 3. Logical Conflict Proofing
When the Reasoning Engine identifies a knowledge conflict within the active network, it verifies correctness through a dual-mechanism verification:
1. **Sub-Inference Consistency**: The engine executes a localized sub-inference loop. Using adjacent knowledge nodes as anchors, it tests the logical compatibility of the conflicting node under the current scenario.
2. **Vector Energy Mapping**: The system measures the vector distance and activation energy of the node's connections in the 3D grid. A conflict is mathematically proven if the vector alignment or activation energy falls below the context-compatibility threshold.
