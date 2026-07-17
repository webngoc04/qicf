#include "ollasm-tensor.h"
#include "ollasm-quants.h"
#include <stdio.h>
#include <math.h>
#include <assert.h>
#include <stdlib.h>

int main() {
    // Test 1: tensor allocation
    struct olm_tensor *t = olm_tensor_alloc_2d(OLM_TYPE_F32, 4, 3);
    olm_tensor_set_name(t, "test");
    printf("Tensor: %s, shape=(%ld,%ld), bytes=%zu\n",
           t->name, t->ne[0], t->ne[1], t->n_bytes);
    assert(t->ne[0] == 4);
    assert(t->n_bytes == 4 * 3 * sizeof(float));

    // Test 2: RMS norm
    struct olm_tensor *src = olm_tensor_alloc_1d(OLM_TYPE_F32, 8);
    struct olm_tensor *dst = olm_tensor_alloc_1d(OLM_TYPE_F32, 8);
    float *s = (float*)src->data;
    for (int i = 0; i < 8; i++) s[i] = (float)(i + 1);
    olm_op_rms_norm(dst, src, 1e-5f);
    float *d = (float*)dst->data;
    float ss = 0;
    for (int i = 0; i < 8; i++) ss += d[i] * d[i];
    printf("RMS norm: sum^2 = %f (expect ~1.0)\n", ss / 8);
    assert(fabsf(ss/8 - 1.0f) < 0.01f);

    // Test 3: SiLU
    float *s2 = (float*)src->data;
    s2[0] = 0.0f; s2[1] = 1.0f;
    olm_op_silu(dst, src);
    printf("SiLU(0) = %f (expect 0)\n", d[0]);
    printf("SiLU(1) = %f (expect ~0.731)\n", d[1]);
    assert(fabsf(d[0]) < 0.01f);
    assert(fabsf(d[1] - 0.731f) < 0.01f);

    // Test 4: MatMul
    struct olm_tensor *a = olm_tensor_alloc_2d(OLM_TYPE_F32, 3, 2);
    struct olm_tensor *b = olm_tensor_alloc_2d(OLM_TYPE_F32, 3, 2);
    struct olm_tensor *c = olm_tensor_alloc_2d(OLM_TYPE_F32, 2, 2);
    float *ad = (float*)a->data, *bd = (float*)b->data;
    for (int i = 0; i < 6; i++) ad[i] = i + 1;
    for (int i = 0; i < 6; i++) bd[i] = (i + 1) * 2;
    olm_op_matmul(c, a, b);
    float *cd = (float*)c->data;
    printf("MatMul[0][0] = %f (expect 28)\n", cd[0]);
    printf("MatMul[1][1] = %f (expect 154)\n", cd[3]);
    assert(fabsf(cd[0] - 28.0f) < 0.001f);
    assert(fabsf(cd[3] - 154.0f) < 0.001f);

    // Test 5: Softmax
    struct olm_tensor *sm_src = olm_tensor_alloc_1d(OLM_TYPE_F32, 4);
    struct olm_tensor *sm_dst = olm_tensor_alloc_1d(OLM_TYPE_F32, 4);
    float *sm_s = (float*)sm_src->data;
    sm_s[0] = 1.0f; sm_s[1] = 2.0f; sm_s[2] = 3.0f; sm_s[3] = 4.0f;
    olm_op_softmax(sm_dst, sm_src);
    float *sm_d = (float*)sm_dst->data;
    float sum = 0;
    for (int i = 0; i < 4; i++) sum += sm_d[i];
    printf("Softmax sum = %f (expect 1.0)\n", sum);
    assert(fabsf(sum - 1.0f) < 0.001f);

    // Test 6: Quantized MatMul Vec
    struct olm_tensor *q = olm_tensor_alloc_2d(OLM_TYPE_Q4_0, 32, 4);
    struct olm_tensor *v = olm_tensor_alloc_1d(OLM_TYPE_F32, 32);
    struct olm_tensor *r = olm_tensor_alloc_1d(OLM_TYPE_F32, 4);
    float *qf = malloc(32 * 4 * sizeof(float));
    for (int i = 0; i < 32 * 4; i++) qf[i] = ((float)(i % 32) - 16) * 0.1f;
    float *vd = (float*)v->data;
    for (int i = 0; i < 32; i++) vd[i] = (float)(i - 16) * 0.1f;
    for (int row = 0; row < 4; row++)
        quantize_row_q4_0_ref(qf + row * 32, (olm_block_q4_0*)q->data + row, 32);
    olm_op_mul_mat_vec(r, q, v);
    float *rd = (float*)r->data;
    printf("Q4_0 matmul vec[0] = %f\n", rd[0]);
    assert(isfinite(rd[0]));

    // Test 7: Graph builder
    struct olm_graph *g = olm_graph_build_llama(32, 4096, 32, 8192, OLM_TYPE_Q4_0);
    printf("Graph: %d nodes\n", g->n_nodes);
    assert(g->n_nodes > 0);

    // Test 8: Flash attention
    struct olm_tensor *q_att = olm_tensor_alloc_2d(OLM_TYPE_F32, 64, 4);
    struct olm_tensor *k_att = olm_tensor_alloc_2d(OLM_TYPE_F32, 64, 8);
    struct olm_tensor *v_att = olm_tensor_alloc_2d(OLM_TYPE_F32, 64, 8);
    struct olm_tensor *o_att = olm_tensor_alloc_2d(OLM_TYPE_F32, 64, 4);
    float *qd = (float*)q_att->data, *kd = (float*)k_att->data;
    float *vd_att = (float*)v_att->data;
    for (int i = 0; i < 4*64; i++) qd[i] = sinf(i * 0.1f);
    for (int i = 0; i < 8*64; i++) kd[i] = cosf(i * 0.1f);
    for (int i = 0; i < 8*64; i++) vd_att[i] = (float)(i % 64) / 64.0f;
    olm_op_flash_attn(o_att, q_att, k_att, v_att, 0.125f, true);
    printf("Flash attn[0][0] = %f\n", ((float*)o_att->data)[0]);
    assert(isfinite(((float*)o_att->data)[0]));

    // Cleanup
    free(qf);
    olm_tensor_free(t); olm_tensor_free(src); olm_tensor_free(dst);
    olm_tensor_free(a); olm_tensor_free(b); olm_tensor_free(c);
    olm_tensor_free(sm_src); olm_tensor_free(sm_dst);
    olm_tensor_free(q); olm_tensor_free(v); olm_tensor_free(r);
    olm_tensor_free(q_att); olm_tensor_free(k_att); olm_tensor_free(v_att); olm_tensor_free(o_att);
    olm_graph_free(g);

    printf("\n=== ALL TENSOR TESTS PASSED ===\n");
    return 0;
}
