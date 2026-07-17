# QICF Spec Part 3: Execution Model & Vulkan Ray-Traced Activation

This document specifies the execution model of the **olllasm** runtime, detail how weights are mapped, and how GPU hardware ray-tracing (Vulkan API) is utilized to route activations.

## 1. Memory Mapping & Modular Execution Pipeline
1. **CPU Decoder**: When a prompt/query is received, the CPU decodes the initial tokens.
2. **Modular Memory Mapping (`mmap`)**: Based on the active query context, the relevant Knowledge Blocks are mapped (`mmap`ed) from disk into system RAM and GPU VRAM dynamically. Only the active sectors of the model are kept hot.
3. **GPU Token Duplication**: The GPU duplicates the "root token" by the exact number of active QICF model shards loaded.
4. **Multi-threaded Execution**: Multi-threaded execution runs concurrently across these sharded segments.

## 2. 2D-to-3D Model Projection & Condensation (Converter)
The compilation pipeline converts traditional flat weights (such as GGUF) into the QICF structured hierarchy:
- **GGUF-to-Knowledge Mapping**: Individual tensors and parameter groups from GGUF files are mapped to candidate Knowledge Blocks (Medium Level) in QICF, using GGUF metadata as initial layout guidelines.
- **Knowledge Condensation (Distillation)**: Rather than raw copying, a condensation algorithm (such as dynamic weight clustering or pruning) is applied to distill and compress GGUF weights into highly dense Core Knowledge Nodes (Micro Level), removing redundant parameters.
- **Volumetric 3D Projection**: The distilled weights are projected into the 3D coordinate space $(x, y, z)$. Matrix rows/columns and relational connections are translated into spatial proximity, positioning correlated knowledge nodes close to each other.
- **BVH Box Fitting**: Bounding boxes (AABBs) are calculated around the boundaries of each 3D cluster, defining the limits for Vulkan's Bounding Volume Hierarchies (BVH).

## 3. Ray-Traced Activation Routing (GPU RT Core Acceleration)
Rather than executing every layer sequentially, QICF routes activations using ray-tracing hardware:
- **Vulkan API & SPIR-V**: The GPU interface is implemented in Vulkan. GLSL shaders are compiled into SPIR-V binaries to handle Ray-Query calculations.
- **Bounding Volume Hierarchies (BVH)**: The 3D boundaries of the medium-level Knowledge Blocks are organized into Vulkan Bounding Volume Hierarchies (BVH) as Axis-Aligned Bounding Boxes (AABB).
- **Activation Rays**: Input queries and root tokens are mapped as rays cast directly into the Vulkan BVH structure.
- **Ray-Box Intersection**: The GPU uses Vulkan ray-query extensions (e.g., `VK_KHR_ray_query`) to execute hardware-accelerated ray-box intersection tests.
- **Hardware-Accelerated Glow**: When an activation ray intersects a cluster's AABB bounding box, the corresponding nodes "glow" (activate) and are scheduled for execution on the GPU's register compute path, bypassing inactive parts of the network.
