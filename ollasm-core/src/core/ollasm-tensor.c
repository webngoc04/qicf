#include "ollasm-tensor.h"
#include "ollasm-quants.h"
#include "ollasm-format.h"
#include "olm_cpu.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <stdio.h>

#ifndef MIN
#define MIN(a,b) ((a)<(b)?(a):(b))
#endif
#ifndef MAX
#define MAX(a,b) ((a)>(b)?(a):(b))
#endif

// ─── SIMD Dispatch ───
olm_matmul_fn_t olm_matmul_fn = NULL;
olm_rms_norm_fn_t olm_rms_norm_fn = NULL;
olm_vec_dot_q4_0_q8_0_fn_t olm_vec_dot_q4_0_q8_0_fn = NULL;

void olm_init(void) {
    olm_init_cpu();
}

static void matmul_ref(float *dst, const float *a, const float *b, int m, int n, int k) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int l = 0; l < k; l++) {
                sum += a[i * k + l] * b[j * k + l];
            }
            dst[i * n + j] = sum;
        }
    }
}

static void rms_norm_ref(float *dst, const float *src, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += src[i] * src[i];
    float scale = 1.0f / sqrtf(ss / n + eps);
    for (int i = 0; i < n; i++) dst[i] = src[i] * scale;
}

// ─── Tensor allocation ───
static size_t type_size(enum olm_type type) {
    switch (type) {
        case OLM_TYPE_F32:  return sizeof(float);
        case OLM_TYPE_F16:  return sizeof(uint16_t);
        default:            return olm_type_size(type);
    }
}

struct olm_tensor *olm_tensor_alloc(enum olm_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    struct olm_tensor *t = calloc(1, sizeof(*t));
    t->type = type;
    t->ne[0] = ne0 ? ne0 : 1;
    t->ne[1] = ne1 ? ne1 : 1;
    t->ne[2] = ne2 ? ne2 : 1;
    t->ne[3] = ne3 ? ne3 : 1;
    t->n_dims = 4;
    while (t->n_dims > 1 && t->ne[t->n_dims-1] == 1) t->n_dims--;
    t->is_quantized = (type > OLM_TYPE_BF16);
    t->n_bytes = olm_tensor_nbytes(t);
    t->data = calloc(1, t->n_bytes);
    t->nb[0] = type_size(type);
    for (int i = 1; i < OLM_MAX_DIMS; i++)
        t->nb[i] = t->nb[i-1] * t->ne[i-1];
    return t;
}

struct olm_tensor *olm_tensor_alloc_1d(enum olm_type type, int64_t ne0) {
    return olm_tensor_alloc(type, ne0, 1, 1, 1);
}

struct olm_tensor *olm_tensor_alloc_2d(enum olm_type type, int64_t ne0, int64_t ne1) {
    return olm_tensor_alloc(type, ne0, ne1, 1, 1);
}

void olm_tensor_free(struct olm_tensor *t) {
    if (!t) return;
    free(t->data);
    free(t);
}

void olm_tensor_set_name(struct olm_tensor *t, const char *name) {
    strncpy(t->name, name, OLM_MAX_NAME - 1);
}

size_t olm_tensor_nbytes(const struct olm_tensor *t) {
    if (t->is_quantized) {
        int64_t n_blocks = 1;
        for (int i = 0; i < t->n_dims; i++) {
            if (i == 0)
                n_blocks = t->ne[i] / olm_type_nelements(t->type);
            else
                n_blocks *= t->ne[i];
        }
        if (n_blocks == 0) n_blocks = 1;
        return n_blocks * olm_type_size(t->type);
    }
    size_t sz = type_size(t->type);
    for (int i = 0; i < t->n_dims; i++) sz *= t->ne[i];
    return sz;
}

int64_t olm_tensor_nelements(const struct olm_tensor *t) {
    int64_t n = 1;
    for (int i = 0; i < t->n_dims; i++) n *= t->ne[i];
    return n;
}

// ─── Graph ───
struct olm_graph *olm_graph_alloc(int capacity) {
    struct olm_graph *g = calloc(1, sizeof(*g));
    g->capacity = capacity;
    g->nodes = calloc(capacity, sizeof(struct olm_tensor *));
    return g;
}

void olm_graph_free(struct olm_graph *g) {
    if (!g) return;
    for (int i = 0; i < g->n_nodes; i++)
        olm_tensor_free(g->nodes[i]);
    free(g->nodes);
    free(g);
}

void olm_graph_add(struct olm_graph *g, struct olm_tensor *t) {
    if (g->n_nodes >= g->capacity) {
        g->capacity *= 2;
        g->nodes = realloc(g->nodes, g->capacity * sizeof(struct olm_tensor *));
    }
    g->nodes[g->n_nodes++] = t;
}

// ─── RMS Norm ───
void olm_op_rms_norm(struct olm_tensor *dst, const struct olm_tensor *src, float eps) {
    assert(dst->type == OLM_TYPE_F32 && src->type == OLM_TYPE_F32);
    int64_t n = src->ne[0];
    int64_t rows = olm_tensor_nelements(src) / n;
    for (int64_t i = 0; i < rows; i++) {
        if (olm_rms_norm_fn)
            olm_rms_norm_fn((float*)dst->data + i*n, (const float*)src->data + i*n, n, eps);
        else
            rms_norm_ref((float*)dst->data + i*n, (const float*)src->data + i*n, n, eps);
    }
}

// ─── RoPE ───
void olm_op_rope(struct olm_tensor *dst, const struct olm_tensor *src, int n_dims, int mode, int n_ctx) {
    assert(dst->type == OLM_TYPE_F32 && src->type == OLM_TYPE_F32);
    int64_t n_embd = src->ne[0];
    int64_t n_tokens = olm_tensor_nelements(src) / n_embd;
    memcpy(dst->data, src->data, olm_tensor_nbytes(src));
    float *d = (float*)dst->data;
    for (int64_t tok = 0; tok < n_tokens; tok++) {
        float *row = d + tok * n_embd;
        float theta_base = 10000.0f;
        for (int i = 0; i < n_dims; i += 2) {
            int pos = mode == 0 ? tok : (n_ctx - 1 - tok);
            float theta = powf(theta_base, -2.0f * i / n_dims);
            float cos_val = cosf(pos * theta);
            float sin_val = sinf(pos * theta);
            float x0 = row[i];
            float x1 = row[i + 1];
            row[i]     = x0 * cos_val - x1 * sin_val;
            row[i + 1] = x0 * sin_val + x1 * cos_val;
        }
    }
}

// ─── Softmax ───
void olm_op_softmax(struct olm_tensor *dst, const struct olm_tensor *src) {
    assert(dst->type == OLM_TYPE_F32 && src->type == OLM_TYPE_F32);
    int64_t n = src->ne[0];
    int64_t rows = olm_tensor_nelements(src) / n;
    const float *s = (const float*)src->data;
    float *d = (float*)dst->data;
    for (int64_t r = 0; r < rows; r++) {
        float maxv = s[r*n];
        for (int64_t i = 1; i < n; i++)
            if (s[r*n + i] > maxv) maxv = s[r*n + i];
        float sum = 0.0f;
        for (int64_t i = 0; i < n; i++) {
            float v = expf(s[r*n + i] - maxv);
            d[r*n + i] = v;
            sum += v;
        }
        float inv_sum = 1.0f / sum;
        for (int64_t i = 0; i < n; i++) d[r*n + i] *= inv_sum;
    }
}

// ─── SiLU ───
void olm_op_silu(struct olm_tensor *dst, const struct olm_tensor *src) {
    assert(dst->type == OLM_TYPE_F32 && src->type == OLM_TYPE_F32);
    int64_t n = olm_tensor_nelements(src);
    const float *s = (const float*)src->data;
    float *d = (float*)dst->data;
    for (int64_t i = 0; i < n; i++)
        d[i] = s[i] / (1.0f + expf(-s[i]));
}

// ─── Add ───
void olm_op_add(struct olm_tensor *dst, const struct olm_tensor *a, const struct olm_tensor *b) {
    assert(dst->type == OLM_TYPE_F32);
    int64_t n = olm_tensor_nelements(a);
    const float *ad = (const float*)a->data;
    const float *bd = (const float*)b->data;
    float *dd = (float*)dst->data;
    for (int64_t i = 0; i < n; i++) dd[i] = ad[i] + bd[i];
}

// ─── Mul ───
void olm_op_mul(struct olm_tensor *dst, const struct olm_tensor *a, const struct olm_tensor *b) {
    assert(dst->type == OLM_TYPE_F32);
    int64_t n = olm_tensor_nelements(a);
    const float *ad = (const float*)a->data;
    const float *bd = (const float*)b->data;
    float *dd = (float*)dst->data;
    for (int64_t i = 0; i < n; i++) dd[i] = ad[i] * bd[i];
}

// ─── Scale ───
void olm_op_scale(struct olm_tensor *dst, const struct olm_tensor *src, float s) {
    assert(dst->type == OLM_TYPE_F32);
    int64_t n = olm_tensor_nelements(src);
    const float *sd = (const float*)src->data;
    float *dd = (float*)dst->data;
    for (int64_t i = 0; i < n; i++) dd[i] = sd[i] * s;
}

// ─── MatMul (F32) ───
void olm_op_matmul(struct olm_tensor *dst, const struct olm_tensor *a, const struct olm_tensor *b) {
    assert(dst->type == OLM_TYPE_F32 && a->type == OLM_TYPE_F32 && b->type == OLM_TYPE_F32);
    int m = a->ne[1], n = b->ne[1], k = a->ne[0];
    assert(k == b->ne[0]);
    if (olm_matmul_fn)
        olm_matmul_fn((float*)dst->data, (const float*)a->data, (const float*)b->data, m, n, k);
    else
        matmul_ref((float*)dst->data, (const float*)a->data, (const float*)b->data, m, n, k);
}

// ─── MatMul Vec (quantized × F32) ───
void olm_op_mul_mat_vec(struct olm_tensor *dst, const struct olm_tensor *a, const struct olm_tensor *b) {
    assert(dst->type == OLM_TYPE_F32 && b->type == OLM_TYPE_F32);
    int64_t n = a->ne[0], m = a->ne[1];
    assert(n == olm_tensor_nelements(b));
    float *d = (float*)dst->data;
    const float *bv = (const float*)b->data;
    if (a->is_quantized && a->type == OLM_TYPE_Q4_0) {
        const olm_block_q4_0 *aq = (const olm_block_q4_0*)a->data;
        olm_block_q8_0 *bq = malloc((n / OLM_QK8_0) * sizeof(olm_block_q8_0));
        quantize_row_q8_0_ref(bv, bq, n);
        if (olm_vec_dot_q4_0_q8_0_fn) {
            for (int64_t i = 0; i < m; i++) {
                const olm_block_q4_0 *row = aq + i * (n / OLM_QK4_0);
                d[i] = olm_vec_dot_q4_0_q8_0_fn(n, row, bq);
            }
        } else {
            for (int64_t i = 0; i < m; i++) {
                const olm_block_q4_0 *row = aq + i * (n / OLM_QK4_0);
                d[i] = ggml_vec_dot_q4_0_q8_0(n, NULL, row, bq);
            }
        }
        free(bq);
    } else if (a->is_quantized && a->type == OLM_TYPE_Q8_0) {
        const olm_block_q8_0 *aq = (const olm_block_q8_0*)a->data;
        olm_block_q8_0 *bq = malloc((n / OLM_QK8_0) * sizeof(olm_block_q8_0));
        quantize_row_q8_0_ref(bv, bq, n);
        for (int64_t i = 0; i < m; i++) {
            d[i] = 0;
            const olm_block_q8_0 *row = aq + i * (n / OLM_QK8_0);
            for (int j = 0; j < n / OLM_QK8_0; j++) {
                float s = 0;
                for (int l = 0; l < OLM_QK8_0; l++)
                    s += row[j].qs[l] * bq[j].qs[l];
                d[i] += s * row[j].d * bq[j].d;
            }
        }
        free(bq);
    } else {
        const float *ad = (const float*)a->data;
        for (int64_t i = 0; i < m; i++) {
            float sum = 0.0f;
            for (int64_t j = 0; j < n; j++)
                sum += ad[i * n + j] * bv[j];
            d[i] = sum;
        }
    }
}

// ─── Copy ───
void olm_op_cpy(struct olm_tensor *dst, const struct olm_tensor *src) {
    memcpy(dst->data, src->data, MIN(olm_tensor_nbytes(dst), olm_tensor_nbytes(src)));
}

// ─── View ───
void olm_op_view(struct olm_tensor *dst, const struct olm_tensor *src, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    dst->data = src->data;
    dst->type = src->type;
    dst->ne[0] = ne0; dst->ne[1] = ne1; dst->ne[2] = ne2; dst->ne[3] = ne3;
    dst->view_src = (struct olm_tensor *)src;
}

// ─── Reshape ───
void olm_op_reshape(struct olm_tensor *dst, const struct olm_tensor *src, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    olm_op_view(dst, src, ne0, ne1, ne2, ne3);
}

// ─── Scaled Dot-Product Attention ───
void olm_op_attention(struct olm_tensor *dst, const struct olm_tensor *q, const struct olm_tensor *k, const struct olm_tensor *v) {
    assert(q->type == OLM_TYPE_F32 && k->type == OLM_TYPE_F32 && v->type == OLM_TYPE_F32);
    int64_t d = q->ne[0], nq = q->ne[1], nk = k->ne[1];
    float scale = 1.0f / sqrtf((float)d);
    float *score = malloc(nq * nk * sizeof(float));
    const float *s = (const float*)q->data;
    const float *sk = (const float*)k->data;
    const float *sv = (const float*)v->data;
    float *d_out = (float*)dst->data;
    for (int i = 0; i < nq; i++) {
        for (int j = 0; j < nk; j++) {
            float sum = 0.0f;
            for (int l = 0; l < d; l++)
                sum += s[i*d + l] * sk[j*d + l];
            score[i*nk + j] = sum * scale;
        }
    }
    for (int i = 0; i < nq; i++) {
        float maxv = score[i*nk];
        for (int j = 1; j < nk; j++)
            if (score[i*nk + j] > maxv) maxv = score[i*nk + j];
        float sum = 0.0f;
        for (int j = 0; j < nk; j++) {
            float v = expf(score[i*nk + j] - maxv);
            score[i*nk + j] = v;
            sum += v;
        }
        float inv_sum = 1.0f / sum;
        for (int j = 0; j < nk; j++) score[i*nk + j] *= inv_sum;
    }
    for (int i = 0; i < nq; i++) {
        for (int l = 0; l < d; l++) {
            float sum = 0.0f;
            for (int j = 0; j < nk; j++)
                sum += score[i*nk + j] * sv[j*d + l];
            d_out[i*d + l] = sum;
        }
    }
    free(score);
}

// ─── Flash Attention (simplified) ───
void olm_op_flash_attn(struct olm_tensor *dst, const struct olm_tensor *q, const struct olm_tensor *k, const struct olm_tensor *v, float softmax_scale, bool is_causal) {
    int64_t d = q->ne[0], nq = q->ne[1], nk = k->ne[1];
    float scale = softmax_scale > 0 ? softmax_scale : 1.0f / sqrtf((float)d);
    float *d_out = (float*)dst->data;
    const float *sq = (const float*)q->data;
    const float *sk = (const float*)k->data;
    const float *sv = (const float*)v->data;
    for (int i = 0; i < nq; i++) {
        float maxv = -INFINITY, sum = 0.0f;
        float tmp[256];
        for (int j = 0; j < nk; j++) {
            if (is_causal && j > i) { tmp[j] = -INFINITY; continue; }
            float s = 0;
            for (int l = 0; l < d; l++) s += sq[i*d + l] * sk[j*d + l];
            s *= scale;
            tmp[j] = s;
            if (s > maxv) maxv = s;
        }
        sum = 0.0f;
        for (int j = 0; j < nk; j++) {
            if (tmp[j] == -INFINITY) { tmp[j] = 0; continue; }
            tmp[j] = expf(tmp[j] - maxv);
            sum += tmp[j];
        }
        float inv_sum = 1.0f / (sum + 1e-10f);
        for (int l = 0; l < d; l++) {
            float val = 0.0f;
            for (int j = 0; j < nk; j++)
                val += tmp[j] * sv[j*d + l];
            d_out[i*d + l] = val * inv_sum;
        }
    }
}

// ─── Graph Builder for LLaMA inference ───
struct olm_graph *olm_graph_build_llama(int n_layers, int n_embd, int n_head, int n_ctx, enum olm_type wtype) {
    int n_nodes = 100 + n_layers * 30;
    struct olm_graph *g = olm_graph_alloc(n_nodes);
    int n_ff = n_embd * 4;
    for (int i = 0; i < n_layers; i++) {
        char name[64];

        snprintf(name, sizeof(name), "blk.%d.attn_norm", i);
        struct olm_tensor *attn_norm = olm_tensor_alloc_1d(OLM_TYPE_F32, n_embd);
        olm_tensor_set_name(attn_norm, name);
        olm_graph_add(g, attn_norm);

        snprintf(name, sizeof(name), "blk.%d.attn_norm_w", i);
        struct olm_tensor *attn_norm_w = olm_tensor_alloc_1d(OLM_TYPE_F32, n_embd);
        olm_tensor_set_name(attn_norm_w, name);
        olm_graph_add(g, attn_norm_w);

        snprintf(name, sizeof(name), "blk.%d.attn_q", i);
        struct olm_tensor *attn_q = olm_tensor_alloc_2d(wtype, n_embd, n_embd);
        olm_tensor_set_name(attn_q, name);
        olm_graph_add(g, attn_q);

        snprintf(name, sizeof(name), "blk.%d.attn_k", i);
        struct olm_tensor *attn_k = olm_tensor_alloc_2d(wtype, n_embd, n_embd);
        olm_tensor_set_name(attn_k, name);
        olm_graph_add(g, attn_k);

        snprintf(name, sizeof(name), "blk.%d.attn_v", i);
        struct olm_tensor *attn_v = olm_tensor_alloc_2d(wtype, n_embd, n_embd);
        olm_tensor_set_name(attn_v, name);
        olm_graph_add(g, attn_v);

        snprintf(name, sizeof(name), "blk.%d.attn_out", i);
        struct olm_tensor *attn_out = olm_tensor_alloc_2d(wtype, n_embd, n_embd);
        olm_tensor_set_name(attn_out, name);
        olm_graph_add(g, attn_out);

        snprintf(name, sizeof(name), "blk.%d.ffn_norm", i);
        struct olm_tensor *ffn_norm = olm_tensor_alloc_1d(OLM_TYPE_F32, n_embd);
        olm_tensor_set_name(ffn_norm, name);
        olm_graph_add(g, ffn_norm);

        snprintf(name, sizeof(name), "blk.%d.ffn_norm_w", i);
        struct olm_tensor *ffn_norm_w = olm_tensor_alloc_1d(OLM_TYPE_F32, n_embd);
        olm_tensor_set_name(ffn_norm_w, name);
        olm_graph_add(g, ffn_norm_w);

        snprintf(name, sizeof(name), "blk.%d.ffn_gate", i);
        struct olm_tensor *ffn_gate = olm_tensor_alloc_2d(wtype, n_embd, n_ff);
        olm_tensor_set_name(ffn_gate, name);
        olm_graph_add(g, ffn_gate);

        snprintf(name, sizeof(name), "blk.%d.ffn_up", i);
        struct olm_tensor *ffn_up = olm_tensor_alloc_2d(wtype, n_embd, n_ff);
        olm_tensor_set_name(ffn_up, name);
        olm_graph_add(g, ffn_up);

        snprintf(name, sizeof(name), "blk.%d.ffn_down", i);
        struct olm_tensor *ffn_down = olm_tensor_alloc_2d(wtype, n_ff, n_embd);
        olm_tensor_set_name(ffn_down, name);
        olm_graph_add(g, ffn_down);
    }
    return g;
}
