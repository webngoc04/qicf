# Design Questions: Vulkan GQA Attention Routing (Resolved)

This document contains the resolved design decisions for implementing the Vulkan ray-traced Grouped Query Attention (GQA) routing.

---

### 1. Key-Value Buffer Quantization
* **Status**: **Resolved** (Use unquantized `F32` directly, leveraging continuous knowledge condensation instead of lossy quantization, followed by lossless compression).
* **Impact**: The Vulkan attention compute shader will read keys and values directly as high-precision `F32` arrays, avoiding lossy dequantization overhead.

---

### 2. GQA Head Layout & Dimension Limits
* **Status**: **Resolved** (Use dynamic head dimensions passed via Push Constants to allow flexibility for various model sizes/configurations).
* **Impact**: The shader will process loops and offsets dynamically using `params.head_dim` rather than relying on hardcoded static sizes.

---

### 3. BVH Intersections: Sphere vs. AABB
* **Status**: **Resolved** (Two-Stage Hierarchical Traversal: Stage 1 uses AABB intersection at the Block level to identify active knowledge clusters, and Stage 2 performs deep Sphere-based intersection tests on Core Knowledge Nodes (CKN) inside those active clusters).
* **Impact**: The query pipeline will chain an initial coarse block-level sweep with a refined node-level sweep to optimize performance and precision.

---

### 4. Output Storage and Chaining
* **Status**: **Resolved** (Keep on GPU: All intermediate processing for Cognitive, Linguistic, and Emotional domains is executed directly on the GPU. The CPU is only used to decode the final outputs into text at the very end).
* **Impact**: We will maintain GPU-device-local buffers for intermediate routing values, minimizing costly device-to-host CPU copies.
