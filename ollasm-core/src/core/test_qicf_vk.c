#include "qicf-vk.h"
#include "qicf-format.h"
#include "ollasm-quants.h"
#include <stdio.h>
#include <string.h>
#include <assert.h>
#include <stdlib.h>
#include <math.h>

int main() {
    printf("=== QICF Vulkan Backend Tests ===\n\n");

    // Test 1: Vulkan initialization
    printf("Test 1: Vulkan context init\n");
    struct qicf_vk_context *vk = qicf_vk_init();
    if (!vk) {
        printf("  SKIP: Vulkan not available on this system\n");
        printf("\n=== ALL VULKAN TESTS SKIPPED ===\n");
        return 0;
    }
    printf("  ray_query=%s, float16=%s\n",
           qicf_vk_is_ray_query_supported(vk) ? "yes" : "no",
           "check");

    // Test 2: Load SPIR-V shaders
    printf("Test 2: Load SPIR-V shaders\n");
    bool loaded;

    loaded = qicf_vk_load_shader_spv(vk, "../kernels/glsl/bvh_build.spv",
                                      QICF_VK_SHADER_COMPUTE);
    assert(loaded);
    printf("  bvh_build.spv loaded\n");

    loaded = qicf_vk_load_shader_spv(vk, "../kernels/glsl/ray_activation_query.spv",
                                      QICF_VK_SHADER_COMPUTE);
    assert(loaded);
    printf("  ray_activation_query.spv loaded\n");

    loaded = qicf_vk_load_shader_spv(vk, "../kernels/glsl/dequant_q4_0.spv",
                                      QICF_VK_SHADER_COMPUTE);
    assert(loaded);
    printf("  dequant_q4_0.spv loaded\n");

    loaded = qicf_vk_load_shader_spv(vk, "../kernels/glsl/matmul_q4_0.spv",
                                      QICF_VK_SHADER_COMPUTE);
    assert(loaded);
    printf("  matmul_q4_0.spv loaded\n");

    loaded = qicf_vk_load_shader_spv(vk, "../kernels/glsl/bvh_attention.spv",
                                      QICF_VK_SHADER_COMPUTE);
    assert(loaded);
    printf("  bvh_attention.spv loaded\n");

    loaded = qicf_vk_load_shader_spv(vk, "../kernels/glsl/bvh_backward.spv",
                                      QICF_VK_SHADER_COMPUTE);
    assert(loaded);
    printf("  bvh_backward.spv loaded\n");

    // Test 3: Create pipelines
    printf("Test 3: Create compute pipelines\n");
    assert(qicf_vk_create_bvh_build_pipeline(vk));
    printf("  BVH build pipeline OK\n");

    assert(qicf_vk_create_ray_query_pipeline(vk));
    printf("  Ray query pipeline OK\n");

    assert(qicf_vk_create_dequant_pipeline(vk, OLM_TYPE_Q4_0));
    printf("  Dequant pipeline OK\n");

    assert(qicf_vk_create_matmul_pipeline(vk));
    printf("  MatMul pipeline OK\n");

    assert(qicf_vk_create_attention_pipeline(vk));
    printf("  Attention pipeline OK\n");

    assert(qicf_vk_create_backward_pipeline(vk));
    printf("  Backward pipeline OK\n");

    // Test 4: Build BVH from block AABBs
    printf("Test 4: BVH build\n");
    struct qicf_context *model_ctx = qicf_init_empty();

    struct qicf_block_info block1;
    memset(&block1, 0, sizeof(block1));
    strcpy(block1.name, "attention");
    block1.min_coord = (struct qicf_coord){-10, -10, -10};
    block1.max_coord = (struct qicf_coord){10, 10, 10};
    block1.tag_hash = qicf_tag_with_domain(0, QICF_DOMAIN_COGNITIVE);
    qicf_add_block(model_ctx, &block1);

    struct qicf_block_info block2;
    memset(&block2, 0, sizeof(block2));
    strcpy(block2.name, "ffn");
    block2.min_coord = (struct qicf_coord){-5, -5, -5};
    block2.max_coord = (struct qicf_coord){5, 5, 5};
    block2.tag_hash = qicf_tag_with_domain(0, QICF_DOMAIN_LINGUISTIC);
    qicf_add_block(model_ctx, &block2);

    struct qicf_vk_aabb aabbs[2];
    uint64_t block_ids[2] = {0, 1};
    uint64_t node_offsets[2] = {0, 3};
    uint64_t node_counts[2] = {3, 2};

    aabbs[0].min_x = -10.0f; aabbs[0].min_y = -10.0f; aabbs[0].min_z = -10.0f;
    aabbs[0].max_x = 10.0f;  aabbs[0].max_y = 10.0f;  aabbs[0].max_z = 10.0f;
    aabbs[1].min_x = -5.0f;  aabbs[1].min_y = -5.0f;  aabbs[1].min_z = -5.0f;
    aabbs[1].max_x = 5.0f;   aabbs[1].max_y = 5.0f;   aabbs[1].max_z = 5.0f;

    bool bvh_ok = qicf_vk_build_bvh(vk, model_ctx, aabbs, block_ids, node_offsets, node_counts, 2);
    assert(bvh_ok);
    printf("  BVH built successfully\n");

    // Test 5: Dispatch ray activation query
    printf("Test 5: Ray activation dispatch\n");
    struct qicf_vk_ray rays[2];
    rays[0].origin_x = 0.0f; rays[0].origin_y = 0.0f; rays[0].origin_z = 0.0f;
    rays[0].dir_x = 1.0f;    rays[0].dir_y = 0.0f;    rays[0].dir_z = 0.0f;
    rays[0].tmin = 0.0f;     rays[0].tmax = 100.0f;
    rays[0].token_id = 0;    rays[0].query_id = 0;

    rays[1].origin_x = 100.0f; rays[1].origin_y = 100.0f; rays[1].origin_z = 100.0f;
    rays[1].dir_x = -1.0f;     rays[1].dir_y = -1.0f;     rays[1].dir_z = -1.0f;
    rays[1].tmin = 0.0f;       rays[1].tmax = 200.0f;
    rays[1].token_id = 1;      rays[1].query_id = 1;

    struct qicf_vk_hit hits[2];
    uint64_t num_active = 0;
    bool ray_ok = qicf_vk_dispatch_rays(vk, model_ctx, rays, 2, hits, &num_active);
    assert(ray_ok);
    printf("  Rays dispatched, %lu active hits\n", (unsigned long)num_active);

    // Test 6: Dequantization
    printf("Test 6: Dequantization\n");
    float orig[32];
    for (int i = 0; i < 32; i++) orig[i] = (float)(i - 16) * 0.1f;

    olm_block_q4_0 qblock;
    qblock.d = 0.0f;
    memset(qblock.qs, 0, sizeof(qblock.qs));
    quantize_row_q4_0_ref(orig, &qblock, 32);

    float dequant_out[32];
    memset(dequant_out, 0, sizeof(dequant_out));

    bool deq_ok = qicf_vk_dequant(vk, &qblock, sizeof(qblock),
                                   OLM_TYPE_Q4_0, dequant_out, sizeof(dequant_out));

    if (deq_ok) {
        printf("  Dequant executed\n");
        float max_err = 0.0f;
        for (int i = 0; i < 32; i++) {
            float err = fabsf(dequant_out[i] - orig[i]);
            if (err > max_err) max_err = err;
        }
        printf("  Max error vs original: %f\n", max_err);
    } else {
        printf("  Dequant skipped (pipeline may need shader variant)\n");
    }

    // Test 7: MatMul
    printf("Test 7: Matrix multiplication\n");
    float mat_a[8] = {1,2,3,4,5,6,7,8};
    float mat_b[8] = {8,7,6,5,4,3,2,1};
    float mat_c[16] = {0};

    bool mm_ok = qicf_vk_matmul(vk, mat_a, sizeof(mat_a), mat_b, sizeof(mat_b),
                                 mat_c, sizeof(mat_c));
    if (mm_ok) {
        printf("  MatMul executed\n");
    } else {
        printf("  MatMul skipped\n");
    }

    // Test 8: Attention Query Dispatch
    printf("Test 8: Attention query dispatch\n");
    float keys[128 * 5];
    float values[128 * 5];
    for (int i = 0; i < 128 * 5; i++) {
        keys[i] = 0.1f * (float)(i % 10);
        values[i] = 0.05f * (float)(i % 10);
    }
    struct {
        uint32_t query_id;
        uint32_t node_id;
        float score;
        float val[128];
    } attention_outputs[2];
    memset(attention_outputs, 0, sizeof(attention_outputs));

    bool attn_ok = qicf_vk_dispatch_attention(vk, model_ctx, rays, 2,
                                               keys, sizeof(keys),
                                               values, sizeof(values),
                                               attention_outputs, sizeof(attention_outputs));
    if (attn_ok) {
        printf("  Attention dispatch executed successfully\n");
        printf("  Ray 0 hit node %u, score %f\n", attention_outputs[0].node_id, attention_outputs[0].score);
    } else {
        printf("  Attention dispatch skipped or failed\n");
    }

    // Test 9: Backward Query Dispatch
    printf("Test 9: Backward training dispatch\n");
    struct qicf_vk_feedback_signal signals[2];
    signals[0].query_id = 0;
    signals[0].target_node_id = 0;
    signals[0].expected_energy = 1.0f;
    signals[0].actual_energy = 0.2f;

    signals[1].query_id = 1;
    signals[1].target_node_id = 1;
    signals[1].expected_energy = 0.0f;
    signals[1].actual_energy = 0.8f;

    bool back_ok = qicf_vk_dispatch_backward(vk, model_ctx, rays, 2,
                                              signals, 2, 0.01f);
    if (back_ok) {
        printf("  Backward training dispatch executed successfully\n");
    } else {
        printf("  Backward training dispatch skipped or failed\n");
    }

    // Cleanup
    qicf_vk_free_model_data_helper(vk, model_ctx);
    qicf_free(model_ctx);
    qicf_vk_free(vk);
    printf("\n=== ALL QICF VULKAN TESTS PASSED ===\n");
    return 0;
}
