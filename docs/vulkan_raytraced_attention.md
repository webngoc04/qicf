# Vulkan BVH Ray-Traced Grouped Query Attention (GQA) Routing

To accelerate attention routing directly on GPU hardware, **OLLASM** implements ray-traced Grouped Query Attention (GQA) using Vulkan compute shaders and Bounding Volume Hierarchies (BVH).

---

## 1. Architectural Overview

Traditional LLMs execute GQA sequentially across all context matrices. OLLASM routes query activations dynamically by projecting query projections as rays into a 3D BVH representing the model parameters:

```text
       [Query Head Vectors] (Q)
                │
                ▼ (Projected as Rays)
     ┌──────────────────────┐
     │  Vulkan BVH Tree     │
     │  - AABB Ray Queries  │
     └──────────┬───────────┘
                │
                ├──────────► [No Hit] ──► Output Empty / Zero-Attention
                │
                ▼ [Hit Node]
     ┌──────────────────────┐
     │ GQA Dot-Product      │
     │ - Load Keys (K)      │
     │ - Load Values (V)    │
     │ - Blended Output     │
     └──────────────────────┘
```

1. **Rays (Q)**: Query vectors are mapped to rays containing origin coordinates, directions representing projection features, and head IDs.
2. **BVH Traversal**: The Vulkan compute pipeline executes ray-box intersection checks in parallel. Ray traversals identify target Core Knowledge Nodes within Axis-Aligned Bounding Boxes (AABBs).
3. **Grouped Query Attention (GQA)**: For hit nodes, the compute shader performs dot-product query-key matching ($Q \cdot K^T$), scales the weights, and blends the corresponding value vectors ($V$) directly in parallel subgroups.

---

## 2. GLSL Compute Shader Details (`bvh_attention.comp`)

The compute shader handles both the BVH tree traversal and the attention matrix reduction:
* **Storage Buffer Binding 0**: Query Rays (`ActivationRay[]`)
* **Storage Buffer Binding 1**: BVH Node Bounds (`BVHNode[]`)
* **Storage Buffer Binding 2**: Key Weight Matrices (`KeyTensor[]`)
* **Storage Buffer Binding 3**: Value Weight Matrices (`ValueTensor[]`)
* **Storage Buffer Binding 4**: Output Attention Blended Projections (`AttentionResult[]`)

---

## 3. Host Pipeline Integration (`qicf-vk.c`)

The Vulkan C host layer exposes pipeline creation and dispatch functions:

```c
// Creates the GQA attention compute pipeline and compiles SPIR-V shader bindings
bool qicf_vk_create_attention_pipeline(struct qicf_vk_context *ctx);

// Submits query rays, key-values, and retrieves final blended value vectors from GPU
bool qicf_vk_dispatch_attention(struct qicf_vk_context *ctx,
                                 struct qicf_context *model_ctx,
                                 const struct qicf_vk_ray *rays,
                                 uint64_t num_rays,
                                 const float *keys, size_t keys_size,
                                 const float *values, size_t values_size,
                                 void *outputs, size_t outputs_size);
```

---

## 4. Verification and Testing

You can compile and run validation tests via the C test harness:

```bash
cd ollasm-core/src/core
make test_qicf_vk
./test_qicf_vk
```

Output highlights:
```text
Test 2: Load SPIR-V shaders
  bvh_attention.spv loaded
Test 3: Create compute pipelines
  Attention pipeline OK
Test 8: Attention query dispatch
  Attention dispatch executed successfully
```
