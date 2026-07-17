# QICF Spec Part 4: Copy-on-Write (CoW) & Live-Training Rollbacks

This document outlines the versioning, backup, and dynamic update protocols that allow **olllasm** to safely perform online training/fine-tuning during inference without corrupting the model.

## 1. Dynamic Live-Training & Micro-Checksums
- **Dynamic Updates**: The model can update weights dynamically at runtime (inference and learning happen concurrently).
- **Localized Validation**: Instead of a global file hash, each Core Knowledge Node contains its own independent checksum. When a node's weights are modified, only its local checksum is re-calculated.

## 2. BTRFS-Inspired Copy-on-Write (CoW)
To prevent corrupting the active model during training ("bricking" the model):
- **Pre-Write Snapshotting**: Before any modification to a Core Knowledge Node occurs, the system creates a lightweight snapshot of the target node.
- **Physical Allocation**: The updated weights are written to a new offset in the file, leaving the original node intact.
- **Atomic Pointer Flipping**: Once the training step completes and passes local checksum checks, the index tree leaf pointer is atomically updated to the new offset.
- **Rollback Mechanism**: If the training step fails, diverges, or crashes, the system discards the new offset and keeps pointing to the snapshot version, ensuring absolute model stability.
