#include "ollasm-model.h"
#include "ollasm-format.h"
#include "ollasm-quants.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

#define OLM_SCRATCH_FACTOR 8

static float *tensor_data_as_f32(struct olm_tensor *t) {
    return (float *)t->data;
}

static void rms_norm(float *dst, const float *src, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += src[i] * src[i];
    float scale = 1.0f / sqrtf(ss / n + eps);
    for (int i = 0; i < n; i++) dst[i] = src[i] * scale;
}

static void matmul_f32(float *dst, const float *a, const float *b, int m, int n, int k) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int l = 0; l < k; l++)
                sum += a[i * k + l] * b[j * k + l];
            dst[i * n + j] = sum;
        }
    }
}

static void rope(float *row, int pos, int n_dims, int n_embd) {
    float theta_base = 10000.0f;
    for (int i = 0; i < n_dims; i += 2) {
        float theta = powf(theta_base, -2.0f * i / n_dims);
        float cos_val = cosf(pos * theta);
        float sin_val = sinf(pos * theta);
        float x0 = row[i];
        float x1 = row[i + 1];
        row[i]     = x0 * cos_val - x1 * sin_val;
        row[i + 1] = x0 * sin_val + x1 * cos_val;
    }
}

static void softmax(float *dst, const float *src, int n) {
    float maxv = src[0];
    for (int i = 1; i < n; i++)
        if (src[i] > maxv) maxv = src[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        float v = expf(src[i] - maxv);
        dst[i] = v;
        sum += v;
    }
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < n; i++) dst[i] *= inv_sum;
}

static void silu(float *dst, const float *src, int n) {
    for (int i = 0; i < n; i++)
        dst[i] = src[i] / (1.0f + expf(-src[i]));
}

static int quantized_matmul_vec(float *dst, const struct olm_tensor *a, const float *b, int m, int k) {
    const olm_block_q4_0 *aq = (const olm_block_q4_0 *)a->data;
    int n_blocks = k / OLM_QK4_0;
    float *bq = malloc(k * sizeof(float));
    for (int i = 0; i < n_blocks; i++) {
        float d = aq[i].d;
        for (int j = 0; j < OLM_QK4_0; j++) {
            int8_t val = (aq[i].qs[j / 2] >> (4 * (j % 2))) & 0xF;
            bq[i * OLM_QK4_0 + j] = (val - 8) * d;
        }
    }
    for (int i = 0; i < m; i++) {
        float sum = 0.0f;
        for (int j = 0; j < k; j++)
            sum += bq[i * k + j] * b[j];
        dst[i] = sum;
    }
    free(bq);
    return 0;
}

static int weighted_matmul(float *dst, const struct olm_tensor *w, const float *in, int m, int k) {
    matmul_f32(dst, (const float *)w->data, in, m, 1, k);
    return 0;
}

static int find_tensor_by_name(const struct olm_context *ctx, const char *name) {
    int64_t n = olm_get_n_tensors(ctx);
    for (int64_t i = 0; i < n; i++) {
        if (strcmp(olm_get_tensor_name(ctx, i), name) == 0) return (int)i;
    }
    return -1;
}

static int tensor_type(const struct olm_context *ctx, int tid) {
    return (int)olm_get_tensor_type(ctx, tid);
}

static const void *tensor_data(const struct olm_context *ctx, int tid) {
    return olm_get_tensor_data(ctx, tid);
}

static struct olm_tensor *load_weight_f32(const struct olm_context *ctx, const char *name, int64_t ne0, int64_t ne1) {
    int tid = find_tensor_by_name(ctx, name);
    if (tid < 0) return NULL;
    enum olm_type wtype = tensor_type(ctx, tid);
    const void *src = tensor_data(ctx, tid);
    struct olm_tensor *t = olm_tensor_alloc(OLM_TYPE_F32, ne0, ne1, 1, 1);
    olm_tensor_set_name(t, name);
    if (wtype == OLM_TYPE_F32) {
        memcpy(t->data, src, ne0 * ne1 * sizeof(float));
    } else {
        dequantize_row(wtype, src, (float *)t->data, ne0 * ne1);
    }
    return t;
}

static double kv_get_f64(const struct olm_context *ctx, const char *key, double def) {
    int64_t id = olm_find_key(ctx, key);
    if (id < 0) return def;
    if (olm_get_kv_type(ctx, id) == OLM_KV_FLOAT32) return olm_get_val_f32(ctx, id);
    if (olm_get_kv_type(ctx, id) == OLM_KV_FLOAT64) return olm_get_val_f64(ctx, id);
    if (olm_get_kv_type(ctx, id) == OLM_KV_UINT32) return olm_get_val_u32(ctx, id);
    if (olm_get_kv_type(ctx, id) == OLM_KV_INT32) return olm_get_val_i32(ctx, id);
    return def;
}

struct olm_model *olm_model_load(const char *path) {
    struct olm_model *m = calloc(1, sizeof(*m));
    if (!m) return NULL;

    struct olm_init_params params = { .no_alloc = false };
    struct olm_context *ctx = olm_init_from_file(path, params);
    if (!ctx) { fprintf(stderr, "Failed to open model: %s\n", path); free(m); return NULL; }

    int64_t kid = olm_find_key(ctx, "general.architecture");
    if (kid >= 0) {
        const char *arch = olm_get_val_str(ctx, kid);
        (void)arch;
    }

    int64_t id;

    id = olm_find_key(ctx, "llama.embedding_length");
    m->n_embd   = id >= 0 ? (int)kv_get_f64(ctx, "llama.embedding_length", 4096) : 4096;
    m->n_head   = (int)kv_get_f64(ctx, "llama.attention.head_count",
                     (int)kv_get_f64(ctx, "llama.head_count", 32));
    m->n_head_kv = (int)kv_get_f64(ctx, "llama.attention.head_count_kv",
                      (int)kv_get_f64(ctx, "llama.head_count_kv", m->n_head));
    m->n_layers = (int)kv_get_f64(ctx, "llama.block_count", 32);
    m->n_ctx    = (int)kv_get_f64(ctx, "llama.context_length", 2048);
    m->n_vocab  = (int)kv_get_f64(ctx, "llama.vocab_size", 32000);
    m->eps      = 1e-5f;

    if (m->n_head_kv <= 0) m->n_head_kv = m->n_head;

    if (m->n_layers <= 0 || m->n_layers > OLM_MAX_LAYERS) {
        fprintf(stderr, "Invalid n_layers: %d\n", m->n_layers);
        olm_free(ctx);
        free(m); return NULL;
    }

    int n_ff = m->n_embd * 4;
    int n_kv_embd = m->n_embd * m->n_head_kv / m->n_head;

    {
        m->tok_embd = load_weight_f32(ctx, "token_embd.weight", m->n_embd, m->n_vocab);
        if (!m->tok_embd) m->tok_embd = load_weight_f32(ctx, "token_embd", m->n_embd, m->n_vocab);
        if (m->tok_embd) {
        } else {
            fprintf(stderr, "Warning: token_embd.weight not found, creating dummy\n");
            m->tok_embd = olm_tensor_alloc(OLM_TYPE_F32, m->n_embd, m->n_vocab, 1, 1);
        }
    }

    for (int i = 0; i < m->n_layers; i++) {
        struct olm_model_layer *l = &m->layers[i];
        char name[128];

        snprintf(name, sizeof(name), "blk.%d.attn_norm.weight", i);
        l->attn_norm_w = malloc(m->n_embd * sizeof(float));
        int tid = find_tensor_by_name(ctx, name);
        if (tid >= 0) {
            const void *src = tensor_data(ctx, tid);
            enum olm_type wtype = tensor_type(ctx, tid);
            if (wtype == OLM_TYPE_F32) {
                memcpy(l->attn_norm_w, src, m->n_embd * sizeof(float));
            } else {
                dequantize_row(wtype, src, l->attn_norm_w, m->n_embd);
            }
        } else {
            for (int j = 0; j < m->n_embd; j++) l->attn_norm_w[j] = 1.0f;
        }

        snprintf(name, sizeof(name), "blk.%d.ffn_norm.weight", i);
        l->ffn_norm_w = malloc(m->n_embd * sizeof(float));
        tid = find_tensor_by_name(ctx, name);
        if (tid >= 0) {
            const void *src = tensor_data(ctx, tid);
            enum olm_type wtype = tensor_type(ctx, tid);
            if (wtype == OLM_TYPE_F32) {
                memcpy(l->ffn_norm_w, src, m->n_embd * sizeof(float));
            } else {
                dequantize_row(wtype, src, l->ffn_norm_w, m->n_embd);
            }
        } else {
            for (int j = 0; j < m->n_embd; j++) l->ffn_norm_w[j] = 1.0f;
        }

        { char buf[128]; snprintf(buf, sizeof(buf), "blk.%d.attn_q.weight", i);
          l->wq = load_weight_f32(ctx, buf, m->n_embd, m->n_embd); }
        { char buf[128]; snprintf(buf, sizeof(buf), "blk.%d.attn_k.weight", i);
          l->wk = load_weight_f32(ctx, buf, m->n_embd, n_kv_embd); }
        { char buf[128]; snprintf(buf, sizeof(buf), "blk.%d.attn_v.weight", i);
          l->wv = load_weight_f32(ctx, buf, m->n_embd, n_kv_embd); }
        { char buf[128]; snprintf(buf, sizeof(buf), "blk.%d.attn_output.weight", i);
          l->wo = load_weight_f32(ctx, buf, m->n_embd, m->n_embd); }
        { char buf[128]; snprintf(buf, sizeof(buf), "blk.%d.ffn_gate.weight", i);
          l->wgate = load_weight_f32(ctx, buf, m->n_embd, n_ff); }
        { char buf[128]; snprintf(buf, sizeof(buf), "blk.%d.ffn_up.weight", i);
          l->wup = load_weight_f32(ctx, buf, m->n_embd, n_ff); }
        { char buf[128]; snprintf(buf, sizeof(buf), "blk.%d.ffn_down.weight", i);
          l->wdown = load_weight_f32(ctx, buf, n_ff, m->n_embd); }
    }

    {
        m->output_norm_w = malloc(m->n_embd * sizeof(float));
        int out_id = find_tensor_by_name(ctx, "output_norm.weight");
        if (out_id < 0) out_id = find_tensor_by_name(ctx, "output_norm");
        if (out_id >= 0) {
            const void *src = tensor_data(ctx, out_id);
            enum olm_type wtype = tensor_type(ctx, out_id);
            if (wtype == OLM_TYPE_F32) {
                memcpy(m->output_norm_w, src, m->n_embd * sizeof(float));
            } else {
                dequantize_row(wtype, src, m->output_norm_w, m->n_embd);
            }
        } else {
            for (int j = 0; j < m->n_embd; j++) m->output_norm_w[j] = 1.0f;
        }
    }
    {
        m->output_w = load_weight_f32(ctx, "output.weight", m->n_embd, m->n_vocab);
        if (!m->output_w && m->tok_embd) {
            m->output_w = olm_tensor_alloc(OLM_TYPE_F32, m->n_embd, m->n_vocab, 1, 1);
            olm_tensor_set_name(m->output_w, "output.weight");
            memcpy(m->output_w->data, m->tok_embd->data, m->n_embd * m->n_vocab * sizeof(float));
        }
    }

    // kv_cache: cap context at 2048 to avoid over-allocation
    int cache_ctx = m->n_ctx < 2048 ? m->n_ctx : 2048;
    int kv_per_layer = cache_ctx * n_kv_embd;
    m->kv_cache.n_alloc = m->n_layers * kv_per_layer;
    m->kv_cache.k = calloc(m->kv_cache.n_alloc, sizeof(float));
    m->kv_cache.v = calloc(m->kv_cache.n_alloc, sizeof(float));

    // scratch: reuse across layers; one layer = ~25k floats for n_tokens=1
    m->scratch_size = m->n_embd * 16;
    m->scratch = malloc(m->scratch_size * sizeof(float));

    // Sanity check first layer weights
    if (!m->layers[0].wq) {
        printf("  WARNING: layer0.wq not loaded!\n");
    }

    olm_free(ctx);
    return m;
}

void olm_model_free(struct olm_model *m) {
    if (!m) return;
    olm_tensor_free(m->tok_embd);
    for (int i = 0; i < m->n_layers; i++) {
        struct olm_model_layer *l = &m->layers[i];
        free(l->attn_norm_w);
        free(l->ffn_norm_w);
        olm_tensor_free(l->wq);
        olm_tensor_free(l->wk);
        olm_tensor_free(l->wv);
        olm_tensor_free(l->wo);
        olm_tensor_free(l->wgate);
        olm_tensor_free(l->wup);
        olm_tensor_free(l->wdown);
    }
    free(m->output_norm_w);
    olm_tensor_free(m->output_w);
    free(m->kv_cache.k);
    free(m->kv_cache.v);
    free(m->scratch);
    free(m);
}

static float *scratch_alloc(struct olm_model *m, int size, int *offset) {
    if (*offset + size > m->scratch_size) return NULL;
    float *ptr = m->scratch + *offset;
    *offset += size;
    return ptr;
}

int olm_model_eval(struct olm_model *m, const int *tokens, int n_tokens, int n_past, float *logits) {
    if (!m || !tokens || n_tokens <= 0) return -1;
    if (n_past + n_tokens > m->n_ctx) return -2;

    int n_embd = m->n_embd;
    int n_head = m->n_head;
    int n_head_kv = m->n_head_kv;
    int d = n_embd / n_head;
    int n_kv_embd = n_embd * n_head_kv / n_head;
    int n_ff = n_embd * 4;
    int cache_stride = m->kv_cache.n_alloc / m->n_layers; // per-layer cache in floats

    int soff = 0;

    float *embd_in = scratch_alloc(m, n_embd * n_tokens, &soff);
    if (!embd_in) return -3;

    for (int t = 0; t < n_tokens; t++) {
        int tok = tokens[t];
        if (tok >= 0 && tok < m->n_vocab) {
            const float *row = (const float *)m->tok_embd->data + tok * n_embd;
            memcpy(embd_in + t * n_embd, row, n_embd * sizeof(float));
        }
    }
    float *x = embd_in;

    for (int layer = 0; layer < m->n_layers; layer++) {
        struct olm_model_layer *l = &m->layers[layer];
        int soff_l = soff;

        float *attn_normed = scratch_alloc(m, n_embd * n_tokens, &soff);
        if (!attn_normed) return -4;
        for (int t = 0; t < n_tokens; t++) {
            rms_norm(attn_normed + t * n_embd, x + t * n_embd, n_embd, m->eps);
            for (int i = 0; i < n_embd; i++)
                attn_normed[t * n_embd + i] *= l->attn_norm_w[i];
        }

        float *q = scratch_alloc(m, n_embd * n_tokens, &soff);
        float *k = scratch_alloc(m, n_kv_embd * n_tokens, &soff);
        float *v = scratch_alloc(m, n_kv_embd * n_tokens, &soff);

        for (int t = 0; t < n_tokens; t++) {
            const float *in = attn_normed + t * n_embd;
            if (l->wq) weighted_matmul(q + t * n_embd, l->wq, in, n_embd, n_embd);
            if (l->wk) weighted_matmul(k + t * n_kv_embd, l->wk, in, n_kv_embd, n_embd);
            if (l->wv) weighted_matmul(v + t * n_kv_embd, l->wv, in, n_kv_embd, n_embd);

            rope(q + t * n_embd, n_past + t, d * 2, n_embd);
            rope(k + t * n_kv_embd, n_past + t, d * 2, n_kv_embd);
        }


        int kv_head = n_past;
        for (int t = 0; t < n_tokens; t++) {
            int pos = kv_head + t;
            float *kc = m->kv_cache.k + layer * cache_stride + pos * n_kv_embd;
            float *vc = m->kv_cache.v + layer * cache_stride + pos * n_kv_embd;
            memcpy(kc, k + t * n_kv_embd, n_kv_embd * sizeof(float));
            memcpy(vc, v + t * n_kv_embd, n_kv_embd * sizeof(float));
        }

        int total_kv = n_past + n_tokens;

        float *attn_out = scratch_alloc(m, n_embd * n_tokens, &soff);
        for (int t = 0; t < n_tokens; t++) {
            int n_gqa = n_head / n_head_kv;

            for (int h = 0; h < n_head; h++) {
                int kv_h = h / n_gqa;

                float *score = scratch_alloc(m, total_kv, &soff);
                for (int j = 0; j < total_kv; j++) {
                    float sum = 0.0f;
                    const float *qi = q + t * n_embd + h * d;
                    const float *kj = m->kv_cache.k + layer * cache_stride + j * n_kv_embd + kv_h * d;
                    for (int l = 0; l < d; l++)
                        sum += qi[l] * kj[l];
                    score[j] = sum / sqrtf((float)d);
                }

                softmax(score, score, total_kv);

                for (int l = 0; l < d; l++) {
                    float sum = 0.0f;
                    for (int j = 0; j < total_kv; j++) {
                        sum += score[j] * (m->kv_cache.v + layer * cache_stride + j * n_kv_embd + kv_h * d)[l];
                    }
                    attn_out[t * n_embd + h * d + l] = sum;
                }

                soff = soff_l; // reset scratch for next head
            }
        }


        soff = soff_l;

        if (l->wo) {
            float *proj = scratch_alloc(m, n_embd * n_tokens, &soff);
            for (int t = 0; t < n_tokens; t++) {
                weighted_matmul(proj + t * n_embd, l->wo, attn_out + t * n_embd, n_embd, n_embd);
                for (int i = 0; i < n_embd; i++)
                    x[t * n_embd + i] += proj[t * n_embd + i];
            }
        } else {
            for (int t = 0; t < n_tokens; t++) {
                for (int i = 0; i < n_embd; i++)
                    x[t * n_embd + i] += attn_out[t * n_embd + i];
            }
        }


        float *ffn_normed = scratch_alloc(m, n_embd * n_tokens, &soff);
        for (int t = 0; t < n_tokens; t++) {
            rms_norm(ffn_normed + t * n_embd, x + t * n_embd, n_embd, m->eps);
            for (int i = 0; i < n_embd; i++)
                ffn_normed[t * n_embd + i] *= l->ffn_norm_w[i];
        }

        float *gate = scratch_alloc(m, n_ff * n_tokens, &soff);
        float *up = scratch_alloc(m, n_ff * n_tokens, &soff);
        float *ffn_out = scratch_alloc(m, n_embd * n_tokens, &soff);

        for (int t = 0; t < n_tokens; t++) {
            const float *in = ffn_normed + t * n_embd;
            if (l->wgate) weighted_matmul(gate + t * n_ff, l->wgate, in, n_ff, n_embd);
            if (l->wup)   weighted_matmul(up + t * n_ff, l->wup, in, n_ff, n_embd);
            silu(gate + t * n_ff, gate + t * n_ff, n_ff);
            for (int i = 0; i < n_ff; i++)
                up[t * n_ff + i] *= gate[t * n_ff + i];
            if (l->wdown) weighted_matmul(ffn_out + t * n_embd, l->wdown, up + t * n_ff, n_embd, n_ff);
        for (int i = 0; i < n_embd; i++)
            x[t * n_embd + i] += ffn_out[t * n_embd + i];
        }

        soff = soff_l; // reuse scratch for next layer
    }

    int last = n_tokens - 1;

    rms_norm(x + last * n_embd, x + last * n_embd, n_embd, m->eps);
    for (int i = 0; i < n_embd; i++)
        x[last * n_embd + i] *= m->output_norm_w[i];

    if (m->output_w) {
        weighted_matmul(logits, m->output_w, x + last * n_embd, m->n_vocab, n_embd);
    } else if (m->tok_embd) {
        weighted_matmul(logits, m->tok_embd, x + last * n_embd, m->n_vocab, n_embd);
    }

    return n_tokens;
}
