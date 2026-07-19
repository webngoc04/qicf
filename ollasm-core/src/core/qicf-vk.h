#ifndef QICF_VK_H
#define QICF_VK_H

#include "qicf-format.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

struct qicf_vk_context;

enum qicf_vk_buffer_usage {
    QICF_VK_BUF_STORAGE_READ,
    QICF_VK_BUF_STORAGE_WRITE,
    QICF_VK_BUF_STORAGE_READ_WRITE,
    QICF_VK_BUF_STAGING,
};

struct qicf_vk_buffer {
    VkBuffer       buf;
    VkDeviceMemory mem;
    size_t         size;
    void          *mapped;
    enum qicf_vk_buffer_usage usage;
    bool           valid;
};

struct qicf_vk_model_data {
    struct qicf_vk_buffer bvh_buffer;
    struct qicf_vk_buffer blocks_buffer;
    struct qicf_vk_buffer nodemap_buffer;
    struct qicf_vk_buffer nodes_buffer;
    uint64_t              bvh_node_count;
    uint64_t              num_blocks;
    bool                  valid;
};

void qicf_vk_free_model_data_helper(struct qicf_vk_context *vk_ctx, struct qicf_context *model_ctx);

#define QICF_VK_MAX_SHADERS      16
#define QICF_VK_MAX_DESCRIPTORS  16
#define QICF_VK_MAX_BUFFERS      64
#define QICF_VK_MAX_BLOCKS       1024
#define QICF_VK_MAX_RAYS         2048

enum qicf_vk_shader_stage {
    QICF_VK_SHADER_COMPUTE,
    QICF_VK_SHADER_RAY_GEN,
    QICF_VK_SHADER_RAY_MISS,
    QICF_VK_SHADER_RAY_CLOSEST_HIT,
};


struct qicf_vk_aabb {
    float min_x, min_y, min_z;
    float max_x, max_y, max_z;
};

struct qicf_vk_ray {
    float origin_x, origin_y, origin_z;
    float dir_x, dir_y, dir_z;
    float tmin, tmax;
    uint32_t token_id, query_id;
};

struct qicf_vk_hit {
    uint32_t block_id;
    float t;
    uint32_t node_id;
    uint32_t hit;
    float activation_strength;
};

struct qicf_vk_context;

struct qicf_vk_model_data *qicf_vk_model_data_alloc(void);
void qicf_vk_model_data_free(VkDevice dev, struct qicf_vk_model_data *md);

struct qicf_vk_context *qicf_vk_init(void);
void qicf_vk_free(struct qicf_vk_context *ctx);

bool qicf_vk_is_ray_query_supported(struct qicf_vk_context *ctx);

bool qicf_vk_load_shader_spv(struct qicf_vk_context *ctx,
                              const char *path,
                              enum qicf_vk_shader_stage stage);
void qicf_vk_unload_shaders(struct qicf_vk_context *ctx);

bool qicf_vk_create_bvh_build_pipeline(struct qicf_vk_context *ctx);
bool qicf_vk_create_ray_query_pipeline(struct qicf_vk_context *ctx);
bool qicf_vk_create_dequant_pipeline(struct qicf_vk_context *ctx,
                                     enum olm_type quant_type);
bool qicf_vk_create_matmul_pipeline(struct qicf_vk_context *ctx);

bool qicf_vk_build_bvh(struct qicf_vk_context *ctx,
                        struct qicf_context *model_ctx,
                        const struct qicf_vk_aabb *aabbs,
                        const uint64_t *block_ids,
                        const uint64_t *node_offsets,
                        const uint64_t *node_counts,
                        uint64_t num_blocks);

bool qicf_vk_dispatch_rays(struct qicf_vk_context *ctx,
                            struct qicf_context *model_ctx,
                            const struct qicf_vk_ray *rays,
                            uint64_t num_rays,
                            struct qicf_vk_hit *hits,
                            uint64_t *out_num_active);

bool qicf_vk_create_software_ray_pipeline(struct qicf_vk_context *ctx);
bool qicf_vk_has_software_fallback_pipeline(struct qicf_vk_context *ctx);

bool qicf_vk_dispatch_software_rays(struct qicf_vk_context *ctx,
                                     struct qicf_context *model_ctx,
                                     const struct qicf_vk_ray *rays,
                                     uint64_t num_rays,
                                     struct qicf_vk_hit *hits,
                                     uint64_t *out_num_active);

bool qicf_vk_dequant(struct qicf_vk_context *ctx,
                      const void *input, size_t input_size,
                      enum olm_type quant_type,
                      void *output, size_t output_size);

bool qicf_vk_matmul(struct qicf_vk_context *ctx,
                     const void *a, size_t a_size,
                     const void *b, size_t b_size,
                     void *output, size_t output_size);

bool qicf_vk_create_attention_pipeline(struct qicf_vk_context *ctx);

bool qicf_vk_dispatch_attention(struct qicf_vk_context *ctx,
                                 struct qicf_context *model_ctx,
                                 const struct qicf_vk_ray *rays,
                                 uint64_t num_rays,
                                 const float *keys, size_t keys_size,
                                 const float *values, size_t values_size,
                                 void *outputs, size_t outputs_size);

struct qicf_vk_feedback_signal {
    uint32_t query_id;
    uint32_t target_node_id;
    float expected_energy;
    float actual_energy;
};

bool qicf_vk_create_backward_pipeline(struct qicf_vk_context *ctx);

bool qicf_vk_dispatch_backward(struct qicf_vk_context *ctx,
                                struct qicf_context *model_ctx,
                                const struct qicf_vk_ray *rays,
                                uint64_t num_rays,
                                const struct qicf_vk_feedback_signal *signals,
                                uint64_t num_signals,
                                float learning_rate);

#endif
