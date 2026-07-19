# Design Questions: Autodiff Engine & Training Pipeline

We need to resolve the core mathematical and hardware design choices for OLLASM's new Autodiff training system.

---

### 1. Autodiff Graph Architecture: Tape-Based vs. Static Graph vs. 3D Volumetric Vector Routing
* **Status**: **Resolved** (Use 3D Volumetric Vector Routing: Training runs directly in the 3D spatial grid. There are no flat sequential layers. Instead, we compute directional gradient forces/vectors in 3D space to route activations).
* **Impact**: We bypass flat computation graphs (either Tape or Static) in favor of a 3D vector energy flow simulation.

---

### 2. Training Target: Weight Tensors vs. 3D Spatial Coordinates
* **Status**: **Resolved** (Train 3D Spatial Coordinates and Routing Vectors: We optimize the physical coordinates $(x, y, z)$ of the Core Knowledge Nodes to dynamically group related concepts based on activation energy, utilizing lossless compression for static weight structures).
* **Impact**: Training adjusts spatial positions of nodes to minimize routing distances for matching contexts.

---

### 3. Loss Function Choice
* **Status**: **Resolved** (Spatial Vector Energy / Distance Loss: The loss function measures spatial alignment, directional vector cosine similarity, and activation energy compatibility within the 3D grid).
* **Impact**: Gradients represent directional pull forces (attraction) or push forces (repulsion) acting on nodes in 3D space.

---

### 4. Hardware Execution: CPU Vector SIMD vs. Vulkan Shaders
* **Status**: **Resolved** (Use CPU Vector SIMD instructions like AVX-512, AVX2, NEON, SVE, and RVV in `olm_cpu.c` to perform training calculations, bypassing Vulkan compute shader implementation for backward passes).
* **Impact**: Backpropagation loops and gradients will be calculated using CPU assembly vector kernels, making debugging mathematically simpler while maintaining high SIMD hardware performance.
