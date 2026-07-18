# QICF Spec Part 8: Vulkan Ray-Traced Activation Architecture

This document describes the current architecture of the Vulkan-accelerated ray-traced activation routing subsystem (`qicf-vk.c` and `ray_activation_query.comp`), including the context-level model association design, persistent buffer management, and the software fallback path.

## 1. Context-Level Model Association (Option B)

GPU/Vulkan buffers are bound directly to `qicf_context` (the model in memory), enabling multiple models concurrently without memory conflicts.

### A. `qicf_context` Backend Data Pointer
In [qicf-format.h](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-format.h#L102):
```c
struct qicf_context {
    // ... existing fields ...
    size_t alignment;
    void *backend_data; // Pointer to store GPU/Vulkan persistent resources
};
```

### B. Vulkan Backend Data Struct (`qicf_vk_model_data`)
Defined in [qicf-vk.h](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-vk.h#L28):
```c
struct qicf_vk_model_data {
    struct qicf_vk_buffer bvh_buffer;      // Persistent BVH nodes (device-local, built once)
    struct qicf_vk_buffer blocks_buffer;   // Persistent BlockMeta array (host-visible)
    struct qicf_vk_buffer nodemap_buffer;  // Persistent node mapping (host-visible)
    uint64_t              bvh_node_count;  // Total count of BVH nodes in the buffer
    uint64_t              num_blocks;      // Number of blocks loaded
    bool                  valid;           // Allocation guard
};
```

### C. Lifecycle Functions
```c
struct qicf_vk_model_data *qicf_vk_model_data_alloc(void);
void qicf_vk_model_data_free(VkDevice dev, struct qicf_vk_model_data *md);
void qicf_vk_free_model_data_helper(struct qicf_vk_context *vk_ctx, struct qicf_context *model_ctx);
```
- `qicf_vk_model_data_alloc` — allocates and zero-initializes, sets `valid = true`
- `qicf_vk_model_data_free` — destroys all three persistent buffers (`bvh_buffer`, `blocks_buffer`, `nodemap_buffer`), then frees the struct
- `qicf_vk_free_model_data_helper` — convenience wrapper that takes `vk_ctx` + `model_ctx`, calls `qicf_vk_model_data_free(vk_ctx->device, model_ctx->backend_data)`, and nulls the pointer

## 2. Function Implementations

### A. `qicf_vk_build_bvh` (line 704)
```c
bool qicf_vk_build_bvh(struct qicf_vk_context *ctx,
                        struct qicf_context *model_ctx,
                        const struct qicf_vk_aabb *aabbs,
                        const uint64_t *block_ids,
                        const uint64_t *node_offsets,
                        const uint64_t *node_counts,
                        uint64_t num_blocks);
```

**Behavior**:
1. Retrieves or allocates `qicf_vk_model_data` in `model_ctx->backend_data`.
2. Packs block AABBs, IDs, offsets, and counts into an std430-aligned host array.
3. Creates persistent buffers in `model_data` only on first call (guarded by `valid`):
   - `blocks_buffer` — host-visible, stores the packed block metadata
   - `bvh_buffer` — device-local, stores the output BVH nodes
   - `nodemap_buffer` — host-visible, stores node offset/count pairs per block
4. Allocates a temporary count buffer (`slot_cnt`) for shader to write node count.
5. Updates descriptors binding `blocks_buffer` (binding 0), `bvh_buffer` (1), count buffer (2).
6. Pushes `num_blocks`, `max_depth`, `cost_traversal`, `cost_intersection` as constants.
7. Dispatches the BVH build compute shader.
8. Reads the node count from the temporary buffer into `md->bvh_node_count`, saves `md->num_blocks`.
9. **Destroys only the temporary count buffer** — the persistent `bvh_buffer`, `blocks_buffer`, and `nodemap_buffer` survive across calls.

### B. `qicf_vk_dispatch_rays` (line 867)
```c
bool qicf_vk_dispatch_rays(struct qicf_vk_context *ctx,
                            struct qicf_context *model_ctx,
                            const struct qicf_vk_ray *rays,
                            uint64_t num_rays,
                            struct qicf_vk_hit *hits,
                            uint64_t *out_num_active);
```

**Behavior**:
1. Retrieves `qicf_vk_model_data` from `model_ctx->backend_data`; returns `false` if null/invalid.
2. Allocates **only** temporary rays buffer (binding 0) and hits buffer (binding 2) for per-dispatch input/output.
3. Binds persistent buffers directly from `model_data`:
   - binding 1: `md->blocks_buffer.buf` (block metadata, filled during BVH build)
   - binding 3: `md->nodemap_buffer.buf` (node offset/count map, filled during BVH build)
4. **No uninitialized device-local buffers are created** — blocks and nodemap are pre-filled host-visible buffers persisted across dispatches.
5. `push_consts.num_blocks` = `(uint32_t)md->num_blocks` (dynamic, not hardcoded).
6. Dispatches the ray activation shader with `(num_rays + 63) / 64` work groups.
7. Copies hits back from GPU, counts active hits, destroys only temp rays + hits buffers.

### C. `qicf_vk_dispatch_software_rays` (line 1108)
```c
bool qicf_vk_dispatch_software_rays(struct qicf_vk_context *ctx,
                                     struct qicf_context *model_ctx,
                                     const struct qicf_vk_ray *rays,
                                     uint64_t num_rays,
                                     struct qicf_vk_hit *hits,
                                     uint64_t *out_num_active);
```

**Behavior** (identical structure to `qicf_vk_dispatch_rays` but uses the software BVH traversal pipeline):
1. Same `model_ctx` → `qicf_vk_model_data` retrieval and validation.
2. Allocates temp rays (binding 0) and hits (binding 2).
3. Binds persistent `md->bvh_buffer.buf` (binding 1) and `md->blocks_buffer.buf` (binding 3) from model data.
4. `push_consts.num_blocks` = `(uint32_t)md->num_blocks`.
5. Dispatches software BVH traversal shader, copies results, destroys only temp buffers.

## 3. Resolved Gaps

The following architectural gaps were identified during development and have been resolved:

| Gap | Resolution |
|---|---|
| BVH buffers destroyed after build, losing the constructed tree | BVH now stored persistently in `md->bvh_buffer`; only temporary count buffer is destroyed |
| Uninitialized device-local buffers bound in ray dispatch | `qicf_vk_dispatch_rays` and `qicf_vk_dispatch_software_rays` bind persistent host-visible `md->blocks_buffer` and `md->nodemap_buffer`/`md->bvh_buffer` — no uninitialized allocations |
| `push_consts.num_blocks` hardcoded to 1 | All dispatches now set `num_blocks = md->num_blocks`, allowing the ray tracer to query the full loaded block space |

