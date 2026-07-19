# Design Questions: Autodiff Engine & Training Pipeline

We need to resolve the core mathematical and hardware design choices for OLLASM's new Autodiff training system.

---

### 1. Autodiff Graph Architecture: Tape-Based vs. Static Graph
* **Question**: Should we implement a dynamic **Tape-Based Autodiff** (similar to PyTorch's autograd / micrograd, which dynamically records forward operations on a tape and executes backpropagation by traversing the tape in reverse) or a **Static Graph-Based Autodiff** (similar to GGML / TensorFlow, where the execution graph is fully constructed before evaluation)?
* **Impact**: Tape-based is flexible and natively handles dynamic 3D ray routing, whereas static graphs are easier to optimize for static memory allocation but harder to integrate with dynamic Vulkan dispatches.

---

### 2. Training Target: Weight Tensors vs. 3D Spatial Coordinates
* **Question**: What are the target parameters we want to optimize during training?
  1. The actual **Neural Weight Tensors** inside the nodes (standard LLaMA weights: $W_q, W_k, W_v, W_{gate}$, etc.)?
  2. The **3D Coordinates** $(x, y, z)$ of the Core Knowledge Nodes (to dynamically cluster semantic categories in the spatial grid)?
  3. Or both?
* **Impact**: Training weight tensors optimizes token generation quality, while training coordinates optimizes routing paths and semantic classification.

---

### 3. Loss Function Choice
* **Question**: Should the loss function be standard **Next-Token Cross-Entropy Loss** (for language models) or a **Spatial Distance Loss** (minimizing the distance between the query ray and target knowledge node coordinates)?
* **Impact**: Cross-entropy optimizes language output accuracy, while spatial distance loss optimizes routing search efficiency.

---

### 4. Hardware Execution: CPU Vector SIMD vs. Vulkan Shaders
* **Status**: **Resolved** (Use CPU Vector SIMD instructions like AVX-512, AVX2, NEON, SVE, and RVV in `olm_cpu.c` to perform training calculations, bypassing Vulkan compute shader implementation for backward passes).
* **Impact**: Backpropagation loops and gradients will be calculated using CPU assembly vector kernels, making debugging mathematically simpler while maintaining high SIMD hardware performance.
