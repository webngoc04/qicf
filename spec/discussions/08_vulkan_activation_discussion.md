# QICF Spec Part 8: Vulkan Ray-Traced Activation Architecture & Gaps

This document analyzes the current design and implementation gaps identified in the Vulkan-accelerated ray-traced activation routing subsystem (`qicf-vk.c` and `ray_activation_query.comp`).

## 1. Identified Architectural Gaps

During our architectural review, we identified several major issues in how Bounding Volume Hierarchies (BVH) are built, stored, and queried within the Vulkan backend.

### A. BVH Lifecycle & Buffer Destruction
In `qicf_vk_build_bvh` (inside [qicf-vk.c](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-vk.c#L652)):
1. The function allocates memory buffers for input blocks, output BVH nodes (`slot_out`), and node counts.
2. It executes the Vulkan compute shader to construct the BVH.
3. **The bug/gap**: Before exiting, the function calls `qicf_vk_destroy_buffer` on all allocated buffers, including the built BVH (`slot_out`). The built BVH is completely discarded, and no reference is saved in the Vulkan context (`qicf_vk_context`).

### B. Uninitialized Buffer Binding in Ray Dispatch
In `qicf_vk_dispatch_rays` (inside [qicf-vk.c](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-vk.c#L775)):
1. When casting activation rays, the function creates new empty buffers for `slot_blocks` and `slot_nodemap` with `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`.
2. These buffers are bound directly to the ray query pipeline via descriptors.
3. **The bug/gap**: These buffers are never filled with any data. The shader (`ray_activation_query.comp`) reads uninitialized device memory, leading to undefined behavior or segmentation faults (due to null/invalid pointer operations in Vulkan memory).

### C. Hardcoded Block Count in Push Constants
In `qicf_vk_dispatch_rays` (inside [qicf-vk.c](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-vk.c#L847)):
```c
struct {
    uint32_t num_rays;
    uint32_t num_blocks;
    float glow_threshold;
    float activation_decay;
} push_consts = { (uint32_t)num_rays, 1, 0.3f, 0.5f };
```
* **The gap**: The block count `num_blocks` is hardcoded to `1`, meaning the ray tracer cannot search beyond the first block even if multiple blocks exist in the model.

---

## 2. Selected Architectural Design: Option B (Context-Level Model Association)

We have decided to proceed with **Option B** (Bản đồ hóa ở cấp độ Model Context) to bind the GPU/Vulkan buffers directly to the `qicf_context` (the model representation in memory). This ensures that the engine can support multiple models concurrently without memory conflicts.

### A. Extending `qicf_context`
We will add a generic backend data pointer to `struct qicf_context` in [qicf-format.h](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-format.h):
```c
struct qicf_context {
    // ... existing fields ...
    size_t alignment;
    void *backend_data; // Pointer to store GPU/Vulkan persistent resources
};
```

### B. Defining the Vulkan Backend Data Struct
In [qicf-vk.h](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-vk.h) or a private structure in [qicf-vk.c](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-vk.c), we will define:
```c
struct qicf_vk_model_data {
    struct qicf_vk_buffer bvh_buffer;      // Holds the constructed BVH nodes
    struct qicf_vk_buffer blocks_buffer;   // Holds BlockMeta array
    struct qicf_vk_buffer nodemap_buffer;  // Holds the mapping from block IDs to node IDs
    uint64_t              bvh_node_count;  // Total count of BVH nodes in the buffer
    uint64_t              num_blocks;      // Number of blocks loaded
};
```

### C. Updates to Functions
1. **`qicf_vk_build_bvh`**:
   * Instead of allocating and destroying `slot_out` locally, it will allocate `struct qicf_vk_model_data` (if not already allocated) and store it in `model_ctx->backend_data`.
   * The BVH, BlockMeta, and NodeMap buffers will be built directly into the persistent buffers owned by `model_ctx->backend_data`.
   * Input host data (e.g. block meta arrays, node maps) will be copied to host-visible device buffers once.

2. **`qicf_vk_dispatch_rays`**:
   * The function signature will be updated to accept the model context:
     ```c
     bool qicf_vk_dispatch_rays(struct qicf_vk_context *vk_ctx,
                                 struct qicf_context *model_ctx,
                                 const struct qicf_vk_ray *rays,
                                 uint64_t num_rays,
                                 struct qicf_vk_hit *hits,
                                 uint64_t *out_num_active);
     ```
   * It will retrieve the `qicf_vk_model_data` from `model_ctx->backend_data`.
   * It will bind the persistent `bvh_buffer`, `blocks_buffer`, and `nodemap_buffer` from the model data directly to descriptor bindings, avoiding any runtime buffer allocation or uninitialized reads.
   * `push_consts.num_blocks` will be set dynamically to `model_data->num_blocks` instead of being hardcoded to `1`.

