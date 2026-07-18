# QICF Spec Part 11: Copy-on-Write (CoW) Disk Persistence Gaps

This document analyzes the gap in the Copy-on-Write (CoW) system between in-memory backups and on-disk block placement.

## 1. The CoW Implementation Gap
In [qicf-cow.c](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-cow.c):
* The CoW rollback/commit protocol is currently implemented entirely **in-memory** by backing up `entry->data` pointers.
* The spec (`spec/04_cow_training.md`) calls for BTRFS-inspired **on-disk** CoW, where updated weights are written to new offsets on disk, and B-Tree index pointers are atomically swapped.

---

## 2. Selected Architectural Design: On-Disk CoW with Link Pruning and Density Compaction

We have decided to proceed with **Option B** (True On-Disk CoW) augmented by an active knowledge pruning and density-based compaction mechanism.

### A. Link Severing (Pruning Incorrect Knowledge)
When incorrect knowledge is identified (e.g. by the Go verifier):
1. The engine severs the links to the incorrect node by updating the B-Tree index pointers and routing table targets, directing activations away from the incorrect node.
2. The incorrect node is marked as dead/pruned.

### B. Density-Based Compaction (Anti-Bloat)
To prevent the model size from expanding indefinitely during training:
1. **Dynamic Density Scaling**: Instead of expanding the physical block boundaries, the engine adjusts weight precision using adaptive quantization. More important ("heavier") knowledge is compacted into denser, higher-precision representations (e.g., packing critical parameters into higher-bit quants or pruning auxiliary weights).
2. **Fixed Volume Constraints**: The physical boundaries of the Knowledge Block (AABB) remain consistent, ensuring the Vulkan BVH does not require resizing or cause VRAM fragmentation.

