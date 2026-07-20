#define _POSIX_C_SOURCE 200809L
#include "ollasm-model.h"
#include "ollasm-format.h"
#include "ollasm-quants.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

#define OLM_SCRATCH_FACTOR 8

static void rms_norm(float *dst, const float *src, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += src[i] * src[i];
    float scale = 1.0f / sqrtf(ss / n + eps);
    for (int i = 0; i < n; i++) dst[i] = src[i] * scale;
}

static void matmul_f32(float *dst, const float *a, const float *b, int m, int n, int k) {
    for (int i = 0; i < m; i++) {
        float sum = 0.0f;
        for (int j = 0; j < k; j++)
            sum += a[i * k + j] * b[j];
        dst[i] = sum;
    }
}

static void rope(float *row, int pos, int n_dims, int n_embd, float theta_base) {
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

static int find_tensor_by_name(const struct olm_context *ctx, const char *name) {
    int64_t n = olm_get_n_tensors(ctx);
    for (int64_t i = 0; i < n; i++) {
        if (strcmp(olm_get_tensor_name(ctx, i), name) == 0) return (int)i;
    }
    return -1;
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

static struct olm_tensor *load_weight_f32(const struct olm_context *ctx, const char *name, int64_t ne0, int64_t ne1) {
    int tid = find_tensor_by_name(ctx, name);
    if (tid < 0) return NULL;
    enum olm_type wtype = (enum olm_type)(int)olm_get_tensor_type(ctx, tid);
    const void *src = olm_get_tensor_data(ctx, tid);
    struct olm_tensor *t = olm_tensor_alloc(OLM_TYPE_F32, ne0, ne1, 1, 1);
    olm_tensor_set_name(t, name);
    if (wtype == OLM_TYPE_F32) {
        memcpy(t->data, src, ne0 * ne1 * sizeof(float));
    } else {
        dequantize_row(wtype, src, (float *)t->data, (int)(ne0 * ne1));
    }
    return t;
}

struct olm_model *olm_model_load(const char *path) {
    struct olm_model *m = calloc(1, sizeof(*m));
    if (!m) return NULL;

    struct olm_init_params params = { .no_alloc = false };
    struct olm_context *ctx = olm_init_from_file(path, params);
    if (!ctx) { fprintf(stderr, "Failed to open model: %s\n", path); free(m); return NULL; }

    int64_t id;

    m->n_embd   = (int)kv_get_f64(ctx, "llama.embedding_length", 4096);
    m->n_head   = (int)kv_get_f64(ctx, "llama.attention.head_count", 32);
    m->n_head_kv = (int)kv_get_f64(ctx, "llama.attention.head_count_kv", m->n_head);
    m->n_layers = (int)kv_get_f64(ctx, "llama.block_count", 32);
    m->n_ctx    = (int)kv_get_f64(ctx, "llama.context_length", 2048);
    m->n_vocab    = (int)kv_get_f64(ctx, "llama.vocab_size", 32000);
    m->eps        = 1e-5f;
    m->rope_freq_base = (float)kv_get_f64(ctx, "llama.rope.freq_base", 10000.0f);
    m->rope_dim = (int)kv_get_f64(ctx, "llama.rope.dimension_count", m->n_embd / m->n_head);
    m->n_threads  = 1;
    m->tp = NULL;

    if (m->n_head_kv <= 0) m->n_head_kv = m->n_head;
    if (m->n_layers <= 0 || m->n_layers > OLM_MAX_LAYERS) {
        fprintf(stderr, "Invalid n_layers: %d\n", m->n_layers);
        olm_free(ctx); free(m); return NULL;
    }

    int n_ff = m->n_embd * 4;
    int n_kv_embd = m->n_embd * m->n_head_kv / m->n_head;

    m->tok_embd = load_weight_f32(ctx, "token_embd.weight", m->n_embd, m->n_vocab);
    if (!m->tok_embd) {
        fprintf(stderr, "Warning: token_embd.weight not found, trying token_embd\n");
        m->tok_embd = load_weight_f32(ctx, "token_embd", m->n_embd, m->n_vocab);
    }
    if (!m->tok_embd) {
        fprintf(stderr, "Warning: token_embd not found either, allocating zero\n");
        m->tok_embd = olm_tensor_alloc(OLM_TYPE_F32, m->n_embd, m->n_vocab, 1, 1);
    }

    for (int i = 0; i < m->n_layers; i++) {
        struct olm_model_layer *l = &m->layers[i];
        char name[128];

        snprintf(name, sizeof(name), "blk.%d.attn_norm.weight", i);
        l->attn_norm_w = malloc(m->n_embd * sizeof(float));
        int tidx = find_tensor_by_name(ctx, name);
        if (tidx >= 0) {
            enum olm_type wtype = (enum olm_type)(int)olm_get_tensor_type(ctx, tidx);
            const void *src = olm_get_tensor_data(ctx, tidx);
            if (wtype == OLM_TYPE_F32)
                memcpy(l->attn_norm_w, src, m->n_embd * sizeof(float));
            else
                dequantize_row(wtype, src, l->attn_norm_w, m->n_embd);
        } else {
            for (int j = 0; j < m->n_embd; j++) l->attn_norm_w[j] = 1.0f;
        }

        snprintf(name, sizeof(name), "blk.%d.ffn_norm.weight", i);
        l->ffn_norm_w = malloc(m->n_embd * sizeof(float));
        tidx = find_tensor_by_name(ctx, name);
        if (tidx >= 0) {
            enum olm_type wtype = (enum olm_type)(int)olm_get_tensor_type(ctx, tidx);
            const void *src = olm_get_tensor_data(ctx, tidx);
            if (wtype == OLM_TYPE_F32)
                memcpy(l->ffn_norm_w, src, m->n_embd * sizeof(float));
            else
                dequantize_row(wtype, src, l->ffn_norm_w, m->n_embd);
        } else {
            for (int j = 0; j < m->n_embd; j++) l->ffn_norm_w[j] = 1.0f;
        }

        char buf[128];
        snprintf(buf, sizeof(buf), "blk.%d.attn_q.weight", i); l->wq = load_weight_f32(ctx, buf, m->n_embd, m->n_embd);
        snprintf(buf, sizeof(buf), "blk.%d.attn_k.weight", i); l->wk = load_weight_f32(ctx, buf, m->n_embd, n_kv_embd);
        snprintf(buf, sizeof(buf), "blk.%d.attn_v.weight", i); l->wv = load_weight_f32(ctx, buf, m->n_embd, n_kv_embd);
        snprintf(buf, sizeof(buf), "blk.%d.attn_output.weight", i); l->wo = load_weight_f32(ctx, buf, m->n_embd, m->n_embd);
        snprintf(buf, sizeof(buf), "blk.%d.ffn_gate.weight", i); l->wgate = load_weight_f32(ctx, buf, m->n_embd, n_ff);
        snprintf(buf, sizeof(buf), "blk.%d.ffn_up.weight", i); l->wup = load_weight_f32(ctx, buf, m->n_embd, n_ff);
        snprintf(buf, sizeof(buf), "blk.%d.ffn_down.weight", i); l->wdown = load_weight_f32(ctx, buf, n_ff, m->n_embd);
    }

    m->output_norm_w = malloc(m->n_embd * sizeof(float));
    int out_id = find_tensor_by_name(ctx, "output_norm.weight");
    if (out_id < 0) out_id = find_tensor_by_name(ctx, "output_norm");
    if (out_id >= 0) {
        enum olm_type wtype = (enum olm_type)(int)olm_get_tensor_type(ctx, out_id);
        const void *src = olm_get_tensor_data(ctx, out_id);
        if (wtype == OLM_TYPE_F32)
            memcpy(m->output_norm_w, src, m->n_embd * sizeof(float));
        else
            dequantize_row(wtype, src, m->output_norm_w, m->n_embd);
    } else {
        for (int j = 0; j < m->n_embd; j++) m->output_norm_w[j] = 1.0f;
    }

    m->output_w = load_weight_f32(ctx, "output.weight", m->n_embd, m->n_vocab);
    if (!m->output_w && m->tok_embd) {
        m->output_w = olm_tensor_alloc(OLM_TYPE_F32, m->n_embd, m->n_vocab, 1, 1);
        olm_tensor_set_name(m->output_w, "output.weight");
        memcpy(m->output_w->data, m->tok_embd->data, m->n_embd * m->n_vocab * sizeof(float));
    }

    // DEBUG: verify embedding loaded correctly
    if (m->tok_embd) {
        float *e = (float*)m->tok_embd->data;
        fprintf(stderr, "DBGLOAD: tok_embd ne=[%ld,%ld] type=%d first=%f\n",
            (long)m->tok_embd->ne[0], (long)m->tok_embd->ne[1],
            (int)m->tok_embd->type, e[0]);
        fprintf(stderr, "DBGLOAD: embd[0][0..2]=[%f,%f,%f] embd[9906][0..2]=[%f,%f,%f]\n",
            e[0*m->n_embd], e[0*m->n_embd+1], e[0*m->n_embd+2],
            e[9906*m->n_embd], e[9906*m->n_embd+1], e[9906*m->n_embd+2]);
    }
    // DEBUG: verify first layer weight loaded correctly
    if (m->n_layers > 0 && m->layers[0].wq) {
        float *w = (float*)m->layers[0].wq->data;
        fprintf(stderr, "DBGLOAD: blk0.wq ne=[%ld,%ld] type=%d first=%f\n",
            (long)m->layers[0].wq->ne[0], (long)m->layers[0].wq->ne[1],
            (int)m->layers[0].wq->type, w[0]);
    }
    if (m->output_w) {
        float *o = (float*)m->output_w->data;
        fprintf(stderr, "DBGLOAD: output_w ne=[%ld,%ld] type=%d first=%f\n",
            (long)m->output_w->ne[0], (long)m->output_w->ne[1],
            (int)m->output_w->type, o[0]);
    }
    {
        int tid = find_tensor_by_name(ctx, "token_embd.weight");
        int qtype = (int)olm_get_tensor_type(ctx, tid);
        const void *src = olm_get_tensor_data(ctx, tid);
        // Check if the first 8 bytes of raw data match expectation
        const uint8_t *raw = (const uint8_t*)src;
        fprintf(stderr, "DBGLOAD: GGUF token_embd: type=%d(%s) blk_size=%zu raw_first8=", qtype, olm_type_name((enum olm_type)qtype), sizeof(olm_block_q6_K));
        for (int i = 0; i < 8; i++) fprintf(stderr, "%02x", raw[i]);
        fprintf(stderr, "\n");
        // Check scratch buffer size vs what's needed now
    }

    int cache_ctx = m->n_ctx < 2048 ? m->n_ctx : 2048;
    int kv_per_layer = cache_ctx * n_kv_embd;
    m->kv_cache.n_alloc = m->n_layers * kv_per_layer;
    m->kv_cache.k = calloc(m->kv_cache.n_alloc, sizeof(float));
    m->kv_cache.v = calloc(m->kv_cache.n_alloc, sizeof(float));

    m->scratch_size = m->n_embd * 16;
    m->scratch = malloc(m->scratch_size * sizeof(float));

    olm_free(ctx);
    return m;
}

void olm_model_free(struct olm_model *m) {
    if (!m) return;
    olm_model_set_n_threads(m, 0);
    olm_tensor_free(m->tok_embd);
    for (int i = 0; i < m->n_layers; i++) {
        struct olm_model_layer *l = &m->layers[i];
        free(l->attn_norm_w); free(l->ffn_norm_w);
        olm_tensor_free(l->wq); olm_tensor_free(l->wk); olm_tensor_free(l->wv); olm_tensor_free(l->wo);
        olm_tensor_free(l->wgate); olm_tensor_free(l->wup); olm_tensor_free(l->wdown);
    }
    free(m->output_norm_w); olm_tensor_free(m->output_w);
    free(m->kv_cache.k); free(m->kv_cache.v); free(m->scratch);
    free(m);
}

static float *scratch_alloc(struct olm_model *m, int size, int *offset) {
    if (*offset + size > m->scratch_size) return NULL;
    float *ptr = m->scratch + *offset;
    *offset += size;
    return ptr;
}

// ========================================================================
// Thread pool & parallel matmul helpers (must precede olm_model_eval)
// ========================================================================

// Per-thread work context for parallel dispatch
struct mt_ctx {
    struct olm_model *m;
    const int *tokens;
    int n_tokens;
    int n_past;
    float *logits;
    int tid;
    int n_threads;
    float *scratch;
    int scratch_size;
};

static void mt_eval_fn(struct mt_ctx *ctx);

static void *mt_worker(void *arg) {
    struct olm_threadpool *tp = (struct olm_threadpool *)arg;
    int tid = 0;
    for (int i = 0; i < tp->n_threads - 1; i++)
        if (pthread_equal(tp->workers[i], pthread_self())) { tid = i + 1; break; }

    // Initial sync: signal ready to main thread
    pthread_barrier_wait(&tp->init_barrier);

    while (1) {
        pthread_barrier_wait(&tp->barrier);
        if (tp->stop) break;
        struct mt_ctx ctx;
        ctx.m = tp->model; ctx.tokens = tp->tokens; ctx.n_tokens = tp->n_tokens;
        ctx.n_past = tp->n_past; ctx.logits = tp->logits;
        ctx.tid = tid; ctx.n_threads = tp->n_threads;
        ctx.scratch = tp->scratch; ctx.scratch_size = tp->scratch_size;
        mt_eval_fn(&ctx);
        pthread_barrier_wait(&tp->barrier2);
    }
    return NULL;
}

void olm_model_set_n_threads(struct olm_model *m, int n_threads) {
    if (!m) return;

    // Destroy existing pool
    if (m->tp) {
        m->tp->stop = 1;
        pthread_barrier_wait(&m->tp->barrier);
        for (int i = 0; i < m->tp->n_threads - 1; i++)
            pthread_join(m->tp->workers[i], NULL);
        pthread_barrier_destroy(&m->tp->init_barrier);
        pthread_barrier_destroy(&m->tp->barrier);
        pthread_barrier_destroy(&m->tp->barrier2);
        free(m->tp->scratch);
        free(m->tp);
        m->tp = NULL;
        m->n_threads = 1;
    }

    if (n_threads <= 1) return;
    if (n_threads > OLM_MAX_THREADS) n_threads = OLM_MAX_THREADS;

    struct olm_threadpool *tp = calloc(1, sizeof(*tp));
    if (!tp) return;

    tp->n_threads = n_threads;
    tp->stop = 0;

    int base = n_threads > 1 ? n_threads : 1;
    int scratch_size = (m->n_embd * 2 + (m->n_embd * m->n_head_kv / m->n_head) * 2)
                     + base * (m->n_embd * 3 + m->n_embd * 4 * 3 + m->n_ctx);
    tp->scratch_size = scratch_size;
    tp->scratch = calloc(scratch_size, sizeof(float));
    if (!tp->scratch) { free(tp); return; }

    pthread_barrier_init(&tp->init_barrier, NULL, n_threads);
    pthread_barrier_init(&tp->barrier, NULL, n_threads);
    pthread_barrier_init(&tp->barrier2, NULL, n_threads);

    for (int i = 0; i < n_threads - 1; i++) {
        if (pthread_create(&tp->workers[i], NULL, mt_worker, tp) != 0) {
            tp->stop = 1;
            for (int j = 0; j < i; j++) pthread_join(tp->workers[j], NULL);
            pthread_barrier_destroy(&tp->init_barrier);
            pthread_barrier_destroy(&tp->barrier);
            pthread_barrier_destroy(&tp->barrier2);
            free(tp->scratch); free(tp);
            return;
        }
    }

    // Wait for all workers to reach init_barrier (they're alive and ready)
    pthread_barrier_wait(&tp->init_barrier);
    // Workers are now waiting at tp->barrier for work dispatch

    m->tp = tp;
    m->n_threads = n_threads;
}

// ========================================================================
// Single-threaded eval
// ========================================================================
int olm_model_eval(struct olm_model *m, const int *tokens, int n_tokens, int n_past, float *logits) {
    if (!m || !tokens || n_tokens <= 0) return -1;
    if (n_past + n_tokens > m->n_ctx) return -2;

    // Ensure scratch buffer is large enough for this call
    // Peak per-layer: proj(n_embd*n_tok) + ffn_normed + gate + up + ffn_out
    //               = 3*n_embd*n_tok + 2*n_ff*n_tok + score(n_past+n_tok)
    // Plus persistant: embd_in = n_embd*n_tok
    // Total: 4*n_embd*n_tok + 2*n_ff*n_tok + (n_past+n_tok)
    int n_ff_est = m->n_embd * 4;
    int needed = 4 * m->n_embd * n_tokens + 2 * n_ff_est * n_tokens + n_past + n_tokens;
    if (needed > m->scratch_size) {
        float *new_scratch = realloc(m->scratch, needed * sizeof(float));
        if (!new_scratch) return -3;
        m->scratch = new_scratch;
        m->scratch_size = needed;
    }

    // Route to threaded path if thread pool is active
    if (m->n_threads > 1 && m->tp) {
        struct olm_threadpool *tp = m->tp;
        tp->model = m;
        tp->tokens = tokens;
        tp->n_tokens = n_tokens;
        tp->n_past = n_past;
        tp->logits = logits;

        // Wake workers (they're waiting at barrier)
        pthread_barrier_wait(&tp->barrier);

        // Main thread works as tid 0
        struct mt_ctx ctx;
        ctx.m = m; ctx.tokens = tokens; ctx.n_tokens = n_tokens;
        ctx.n_past = n_past; ctx.logits = logits;
        ctx.tid = 0; ctx.n_threads = tp->n_threads;
        ctx.scratch = tp->scratch; ctx.scratch_size = tp->scratch_size;
        mt_eval_fn(&ctx);

        // Wait for workers to finish
        pthread_barrier_wait(&tp->barrier2);
        return n_tokens;
    }

    int n_embd = m->n_embd;
    int n_head = m->n_head;
    int n_head_kv = m->n_head_kv;
    int d = n_embd / n_head;
    int n_kv_embd = n_embd * n_head_kv / n_head;
    int n_ff = n_embd * 4;
    int cache_stride = m->kv_cache.n_alloc / m->n_layers;

    int soff = 0;
    float *embd_in = scratch_alloc(m, n_embd * n_tokens, &soff);
    if (!embd_in) return -3;

    for (int t = 0; t < n_tokens; t++) {
        int tok = tokens[t];
        if (tok >= 0 && tok < m->n_vocab)
            memcpy(embd_in + t * n_embd, (const float *)m->tok_embd->data + tok * n_embd, n_embd * sizeof(float));
    }
    float *x = embd_in;
    { int any_nan = 0; for (int i = 0; i < n_embd * n_tokens; i++) if (isnan(x[i])) { any_nan = 1; break; }
      float ss = 0; for (int i = 0; i < n_embd; i++) ss += x[i]*x[i];
      fprintf(stderr, "DBGX: after_embd has_nan=%d rms=%f first5=[%f,%f,%f,%f,%f]\n",
        any_nan, sqrtf(ss/n_embd), x[0], x[1], x[2], x[3], x[4]); }

    for (int layer = 0; layer < m->n_layers; layer++) {
        struct olm_model_layer *l = &m->layers[layer];
        int soff_l = soff;
        // DEBUG: check for nan at start of layer
        { int nn = 0; for (int i = 0; i < n_embd * n_tokens; i++) if (isnan(x[i])) { nn++; break; }
          if (nn) fprintf(stderr, "DBGLAYER: L%d start x has nan!\n", layer); }

        float *attn_normed = scratch_alloc(m, n_embd * n_tokens, &soff);
        if (!attn_normed) return -4;
        for (int t = 0; t < n_tokens; t++) {
            rms_norm(attn_normed + t * n_embd, x + t * n_embd, n_embd, m->eps);
            for (int i = 0; i < n_embd; i++)
                attn_normed[t * n_embd + i] *= l->attn_norm_w[i];
        }
        if (layer == 0) { int nn=0; for(int i=0;i<n_embd;i++)if(isnan(attn_normed[i])){nn=1;break;} fprintf(stderr,"DBGLAYER0: rmsnorm nn=%d a0=%f\n",nn,attn_normed[0]); }

        float *q = scratch_alloc(m, n_embd * n_tokens, &soff);
        float *k = scratch_alloc(m, n_kv_embd * n_tokens, &soff);
        float *v = scratch_alloc(m, n_kv_embd * n_tokens, &soff);

        for (int t = 0; t < n_tokens; t++) {
            const float *in = attn_normed + t * n_embd;
            if (l->wq) matmul_f32(q + t * n_embd, (const float *)l->wq->data, in, n_embd, 1, n_embd);
            if (l->wk) matmul_f32(k + t * n_kv_embd, (const float *)l->wk->data, in, n_kv_embd, 1, n_embd);
            if (l->wv) matmul_f32(v + t * n_kv_embd, (const float *)l->wv->data, in, n_kv_embd, 1, n_embd);
            for (int h = 0; h < n_head; h++)
                rope(q + t * n_embd + h * d, n_past + t, m->rope_dim, n_embd - h * d, m->rope_freq_base);
            for (int h = 0; h < n_head_kv; h++)
                rope(k + t * n_kv_embd + h * d, n_past + t, m->rope_dim, n_kv_embd - h * d, m->rope_freq_base);
        }
        if (layer == 0) { int nn=0,nn2=0; for(int i=0;i<n_embd;i++){if(isnan(q[i]))nn=1;if(isinf(q[i]))nn2=1;} fprintf(stderr,"DBGLAYER0: q nn=%d inf=%d q0=%f\n",nn,nn2,q[0]); }
        if (layer == 0) { int nn=0,nn2=0; for(int i=0;i<n_kv_embd;i++){if(isnan(v[i]))nn=1;if(isinf(v[i]))nn2=1;} fprintf(stderr,"DBGLAYER0: v nn=%d inf=%d v0=%f v%d=%f\n",nn,nn2,v[0],n_kv_embd-1,v[n_kv_embd-1]); }
        if (layer == 0) { int nn=0; for(int i=0;i<n_kv_embd;i++)if(isnan(k[i]))nn=1; fprintf(stderr,"DBGLAYER0: k nn=%d k0=%f\n",nn,k[0]); }

        int kv_head = n_past;
        for (int t = 0; t < n_tokens; t++) {
            int pos = kv_head + t;
            memcpy(m->kv_cache.k + layer * cache_stride + pos * n_kv_embd, k + t * n_kv_embd, n_kv_embd * sizeof(float));
            memcpy(m->kv_cache.v + layer * cache_stride + pos * n_kv_embd, v + t * n_kv_embd, n_kv_embd * sizeof(float));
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
                    for (int l = 0; l < d; l++) sum += qi[l] * kj[l];
                    score[j] = sum / sqrtf((float)d);
                }
                softmax(score, score, total_kv);
                for (int l = 0; l < d; l++) {
                    float sum = 0.0f;
                    for (int j = 0; j < total_kv; j++)
                        sum += score[j] * (m->kv_cache.v + layer * cache_stride + j * n_kv_embd + kv_h * d)[l];
                    attn_out[t * n_embd + h * d + l] = sum;
                }
                // DEBUG per-head
                if (layer == 0 && t == 0) { for (int i = 0; i < d; i++) if (isnan(attn_out[t * n_embd + h * d + i])) { fprintf(stderr,"DBGLAYER0: h=%d has nan!\n",h); break; } }
                soff = soff_l;
            }
        }
        if (layer == 0) { int nn=0; for(int i=0;i<n_embd;i++)if(isnan(attn_out[i])){nn=1;break;} fprintf(stderr,"DBGLAYER0: attn_out nn=%d ao0=%f\n",nn,attn_out[0]); }

        soff = soff_l;
        if (l->wo) {
            float *proj = scratch_alloc(m, n_embd * n_tokens, &soff);
            if (!proj) return -5;
            for (int t = 0; t < n_tokens; t++) {
                matmul_f32(proj + t * n_embd, (const float *)l->wo->data, attn_out + t * n_embd, n_embd, 1, n_embd);
                for (int i = 0; i < n_embd; i++) x[t * n_embd + i] += proj[t * n_embd + i];
            }
        } else {
            for (int t = 0; t < n_tokens; t++)
                for (int i = 0; i < n_embd; i++) x[t * n_embd + i] += attn_out[t * n_embd + i];
        }

        float *ffn_normed = scratch_alloc(m, n_embd * n_tokens, &soff);
        for (int t = 0; t < n_tokens; t++) {
            rms_norm(ffn_normed + t * n_embd, x + t * n_embd, n_embd, m->eps);
            for (int i = 0; i < n_embd; i++) ffn_normed[t * n_embd + i] *= l->ffn_norm_w[i];
        }

        float *gate = scratch_alloc(m, n_ff * n_tokens, &soff);
        float *up = scratch_alloc(m, n_ff * n_tokens, &soff);
        float *ffn_out = scratch_alloc(m, n_embd * n_tokens, &soff);
        if (!gate || !up || !ffn_out) return -6;

        for (int t = 0; t < n_tokens; t++) {
            const float *in = ffn_normed + t * n_embd;
            if (l->wgate) matmul_f32(gate + t * n_ff, (const float *)l->wgate->data, in, n_ff, 1, n_embd);
            if (l->wup)   matmul_f32(up + t * n_ff, (const float *)l->wup->data, in, n_ff, 1, n_embd);
            silu(gate + t * n_ff, gate + t * n_ff, n_ff);
            for (int i = 0; i < n_ff; i++) up[t * n_ff + i] *= gate[t * n_ff + i];
            if (l->wdown) matmul_f32(ffn_out + t * n_embd, (const float *)l->wdown->data, up + t * n_ff, n_embd, 1, n_ff);
            for (int i = 0; i < n_embd; i++) x[t * n_embd + i] += ffn_out[t * n_embd + i];
        }
        if (layer == 0) { int nn=0,ni=0; for(int i=0;i<n_embd;i++){if(isnan(x[i]))nn=1;if(isinf(x[i]))ni=1;} fprintf(stderr,"DBGLAYER0: x after L0 nn=%d inf=%d x0=%f\n",nn,ni,x[0]); }
        soff = soff_l;
    }

    int last = n_tokens - 1;
    rms_norm(x + last * n_embd, x + last * n_embd, n_embd, m->eps);
    for (int i = 0; i < n_embd; i++) x[last * n_embd + i] *= m->output_norm_w[i];

    if (m->output_w)
        matmul_f32(logits, (const float *)m->output_w->data, x + last * n_embd, m->n_vocab, 1, n_embd);
    else if (m->tok_embd)
        matmul_f32(logits, (const float *)m->tok_embd->data, x + last * n_embd, m->n_vocab, 1, n_embd);
    // DEBUG: check input embedding
    { float *e = (float*)m->tok_embd->data;
      float mn = 1e30f, mx = -1e30f, ss = 0;
      for (int i = 0; i < m->n_embd; i++) { float v = e[i]; if (v < mn) mn = v; if (v > mx) mx = v; ss += v*v; }
      fprintf(stderr, "DBGEMB: tok=0 min=%f max=%f rms=%f\n", mn, mx, sqrtf(ss/m->n_embd)); }
    // DEBUG: check X stats
    { float xsum = 0; for (int i = 0; i < n_embd; i++) xsum += fabsf(x[last * n_embd + i]);
      fprintf(stderr, "DBGOUT: x sum|abs|=%f first5=[%f,%f,%f,%f,%f]\n", xsum, x[last*n_embd], x[last*n_embd+1], x[last*n_embd+2], x[last*n_embd+3], x[last*n_embd+4]); }
    // DEBUG: compare matmul result vs manual dot
    { float dot = 0; for (int i = 0; i < n_embd; i++) dot += ((float*)m->tok_embd->data)[118043 * n_embd + i] * x[last * n_embd + i];
      fprintf(stderr, "DBGOUT: tok=118043 manual_dot=%f matmul_logit=%f\n", dot, logits[118043]); }
    { float dot0 = 0; for (int i = 0; i < n_embd; i++) dot0 += ((float*)m->tok_embd->data)[0 * n_embd + i] * x[last * n_embd + i];
      fprintf(stderr, "DBGOUT: tok=0 manual_dot=%f matmul_logit=%f\n", dot0, logits[0]); }

    return n_tokens;
}

// Thread function executed by all threads (including main)
static void mt_eval_fn(struct mt_ctx *ctx);
static void mt_eval_fn(struct mt_ctx *ctx) {
    int tid = ctx->tid, nt = ctx->n_threads;
    struct olm_model *m = ctx->m;
    int n_tokens = ctx->n_tokens, n_past = ctx->n_past;
    float *scratch = ctx->scratch;
    int sc = ctx->scratch_size;

    int n_embd = m->n_embd, n_head = m->n_head, n_head_kv = m->n_head_kv;
    int d = n_embd / n_head, n_kv_embd = n_embd * n_head_kv / n_head, n_ff = n_embd * 4;
    int cache_stride = m->kv_cache.n_alloc / m->n_layers;

    // Shared scratch offsets (layout known to all threads):
    // embd: 0 .. n_embd*n_tokens-1
    // q:     n_embd*n_tokens .. 2*n_embd*n_tokens-1
    // k,v:   following that
    float *embd = scratch;
    float *q = scratch + n_embd * n_tokens;
    float *k_arr = q + n_embd * n_tokens;
    float *v_arr = k_arr + n_kv_embd * n_tokens;

    // scratch for attn_out, proj, ffn_norm etc.
    // Use scratch beyond the embd+q+k+v region for temp per-thread work
    int buf0_off = n_embd * n_tokens + n_embd * n_tokens + n_kv_embd * n_tokens * 2;
    buf0_off = ((buf0_off + 15) / 16) * 16; // align
    int per_thread_temp = (sc - buf0_off) / nt;
    float *temp = scratch + buf0_off + tid * per_thread_temp;
    int temp_cap = per_thread_temp;

    // thread 0: embedding lookup
    if (tid == 0) {
        for (int t = 0; t < n_tokens; t++) {
            int tok = ctx->tokens[t];
            if (tok >= 0 && tok < m->n_vocab)
                memcpy(embd + t * n_embd, (const float *)m->tok_embd->data + tok * n_embd, n_embd * sizeof(float));
        }
    }

    float *x = embd;

    for (int layer = 0; layer < m->n_layers; layer++) {
        struct olm_model_layer *l = &m->layers[layer];

        // --- RMS norm on attn input ---
        int n_elems = n_embd * n_tokens;
        int chunk = (n_elems + nt - 1) / nt;
        int s = tid * chunk, e = s + chunk;
        if (e > n_elems) e = n_elems;
        float *norm_target = temp; // reuse temp
        int norm_needed = n_embd * n_tokens;
        if (norm_needed > temp_cap) { /* fallback handled below */ }

        for (int t = 0; t < n_tokens; t++) {
            int ts = t * n_embd, te = ts + n_embd;
            if (s >= te) continue;
            if (e <= ts) break;
            int ls = (s > ts) ? s - ts : 0;
            int le = (e < te) ? e - ts : n_embd;
            float ss = 0.0f;
            for (int i = ls; i < le; i++) ss += (x + ts)[i] * (x + ts)[i];
            float scale = 1.0f / sqrtf(ss / n_embd + m->eps);
            for (int i = ls; i < le; i++) norm_target[ts + i] = (x + ts)[i] * scale;
            for (int i = ls; i < le; i++) norm_target[ts + i] *= l->attn_norm_w[i];
        }
        pthread_barrier_wait(&m->tp->barrier);

        // --- QKV projections (parallel matmuls) ---
        // Each thread contributes to a portion of the total output rows across all 3 matmuls
        int total_rows_3 = n_embd + n_kv_embd + n_kv_embd; // q + k + v
        int chunk3 = (total_rows_3 + nt - 1) / nt;
        int s3 = tid * chunk3, e3 = s3 + chunk3;
        if (e3 > total_rows_3) e3 = total_rows_3;

        for (int t = 0; t < n_tokens; t++) {
            const float *in = norm_target + t * n_embd;
            // Q: rows 0..n_embd-1, K: rows n_embd..n_embd+n_kv_embd-1, V: rows after K
            if (l->wq) {
                int qs = 0, qe = n_embd;
                int ls = (s3 > qs) ? s3 - qs : 0;
                int le = (e3 < qe) ? e3 - qs : n_embd;
                const float *wq_d = (const float *)l->wq->data;
                for (int i = ls; i < le; i++) {
                    float sum = 0.0f;
                    for (int j = 0; j < n_embd; j++) sum += wq_d[i * n_embd + j] * in[j];
                    q[t * n_embd + i] = sum;
                }
            }
            if (l->wk) {
                int ks = n_embd, ke = n_embd + n_kv_embd;
                int ls = (s3 > ks) ? s3 - ks : 0;
                int le = (e3 < ke) ? e3 - ks : n_kv_embd;
                const float *wk_d = (const float *)l->wk->data;
                for (int i = ls; i < le; i++) {
                    float sum = 0.0f;
                    for (int j = 0; j < n_embd; j++) sum += wk_d[i * n_embd + j] * in[j];
                    k_arr[t * n_kv_embd + i] = sum;
                }
            }
            if (l->wv) {
                int vs = n_embd + n_kv_embd, ve = n_embd + n_kv_embd + n_kv_embd;
                int ls = (s3 > vs) ? s3 - vs : 0;
                int le = (e3 < ve) ? e3 - vs : n_kv_embd;
                const float *wv_d = (const float *)l->wv->data;
                for (int i = ls; i < le; i++) {
                    float sum = 0.0f;
                    for (int j = 0; j < n_embd; j++) sum += wv_d[i * n_embd + j] * in[j];
                    v_arr[t * n_kv_embd + i] = sum;
                }
            }
            // RoPE - parallel over heads
            int heads_per = (n_head + nt - 1) / nt;
            int hs = tid * heads_per, he = hs + heads_per;
            if (he > n_head) he = n_head;
            for (int h = hs; h < he; h++) {
                rope(q + t * n_embd + h * d, n_past + t, m->rope_dim, n_embd - h * d, m->rope_freq_base);
                if (h < n_head_kv)
                    rope(k_arr + t * n_kv_embd + h * d, n_past + t, m->rope_dim, n_kv_embd - h * d, m->rope_freq_base);
            }
        }
        pthread_barrier_wait(&m->tp->barrier);

        // --- KV cache store (thread 0) ---
        if (tid == 0) {
            for (int t = 0; t < n_tokens; t++) {
                int pos = n_past + t;
                memcpy(m->kv_cache.k + layer * cache_stride + pos * n_kv_embd, k_arr + t * n_kv_embd, n_kv_embd * sizeof(float));
                memcpy(m->kv_cache.v + layer * cache_stride + pos * n_kv_embd, v_arr + t * n_kv_embd, n_kv_embd * sizeof(float));
            }
        }
        pthread_barrier_wait(&m->tp->barrier);

        // --- Attention (parallel over heads) ---
        int total_kv = n_past + n_tokens;
        // assert per_thread_temp >= total_kv per head
        float *attn_out = temp + norm_needed; // past the norm buffer
        int n_gqa = n_head / n_head_kv;
        int heads_per2 = (n_head + nt - 1) / nt;
        int hs2 = tid * heads_per2, he2 = hs2 + heads_per2;
        if (he2 > n_head) he2 = n_head;

        for (int t = 0; t < n_tokens; t++) {
            for (int h = hs2; h < he2; h++) {
                int kv_h = h / n_gqa;
                float *score = temp; // reuse temp (after norm is consumed)
                const float *qi = q + t * n_embd + h * d;
                // scores
                for (int j = 0; j < total_kv; j++) {
                    float sum = 0.0f;
                    const float *kj = m->kv_cache.k + layer * cache_stride + j * n_kv_embd + kv_h * d;
                    for (int l = 0; l < d; l++) sum += qi[l] * kj[l];
                    score[j] = sum / sqrtf((float)d);
                }
                softmax(score, score, total_kv);
                for (int l = 0; l < d; l++) {
                    float sum = 0.0f;
                    for (int j = 0; j < total_kv; j++)
                        sum += score[j] * (m->kv_cache.v + layer * cache_stride + j * n_kv_embd + kv_h * d)[l];
                    attn_out[t * n_embd + h * d + l] = sum;
                }
            }
        }
        pthread_barrier_wait(&m->tp->barrier);

        // --- Output projection + residual add (parallel rows) ---
        if (l->wo) {
            int chunk4 = (n_embd + nt - 1) / nt;
            int s4 = tid * chunk4, e4 = s4 + chunk4;
            if (e4 > n_embd) e4 = n_embd;
            for (int t = 0; t < n_tokens; t++) {
                const float *wo_d = (const float *)l->wo->data;
                float *proj_out = temp; // reuse
                for (int i = s4; i < e4; i++) {
                    float sum = 0.0f;
                    for (int j = 0; j < n_embd; j++)
                        sum += wo_d[i * n_embd + j] * attn_out[t * n_embd + j];
                    proj_out[i] = sum;
                }
                for (int i = s4; i < e4; i++) x[t * n_embd + i] += proj_out[i];
            }
        } else {
            int chunk4 = (n_embd * n_tokens + nt - 1) / nt;
            int s4 = tid * chunk4, e4 = s4 + chunk4;
            if (e4 > n_embd * n_tokens) e4 = n_embd * n_tokens;
            for (int i = s4; i < e4; i++) x[i] += attn_out[i];
        }
        pthread_barrier_wait(&m->tp->barrier);

        // --- FFN RMS norm + gate/up matmuls + SiLU + down matmul + residual ---
        for (int t = 0; t < n_tokens; t++) {
            const float *in = x + t * n_embd;

            // RMS norm (parallel)
            {
                int chunk5 = (n_embd + nt - 1) / nt;
                int s5 = tid * chunk5, e5 = s5 + chunk5;
                if (e5 > n_embd) e5 = n_embd;
                float *fn = temp;
                float ss = 0.0f;
                for (int i = s5; i < e5; i++) ss += in[i] * in[i];
                float scale = 1.0f / sqrtf(ss / n_embd + m->eps);
                for (int i = s5; i < e5; i++) fn[i] = in[i] * scale;
                for (int i = s5; i < e5; i++) fn[i] *= l->ffn_norm_w[i];
            }
            pthread_barrier_wait(&m->tp->barrier);

            // gate+up matmuls (parallel over combined rows)
            int total_gu = n_ff + n_ff;
            int chunk6 = (total_gu + nt - 1) / nt;
            int s6 = tid * chunk6, e6 = s6 + chunk6;
            if (e6 > total_gu) e6 = total_gu;
            float *fn = temp; // normed input
            float *gate = temp + n_embd; // after norm
            float *up = gate + n_ff;

            // gate portion
            if (l->wgate) {
                int gs = 0, ge = n_ff;
                int ls = (s6 > gs) ? s6 - gs : 0;
                int le = (e6 < ge) ? e6 - gs : n_ff;
                const float *wg_d = (const float *)l->wgate->data;
                for (int i = ls; i < le; i++) {
                    float sum = 0.0f;
                    for (int j = 0; j < n_embd; j++) sum += wg_d[i * n_embd + j] * fn[j];
                    gate[i] = sum;
                }
            }
            // up portion
            if (l->wup) {
                int us = n_ff, ue = n_ff + n_ff;
                int ls = (s6 > us) ? s6 - us : 0;
                int le = (e6 < ue) ? e6 - us : n_ff;
                const float *wu_d = (const float *)l->wup->data;
                for (int i = ls; i < le; i++) {
                    float sum = 0.0f;
                    for (int j = 0; j < n_embd; j++) sum += wu_d[i * n_embd + j] * fn[j];
                    up[i] = sum;
                }
            }
            pthread_barrier_wait(&m->tp->barrier);

            // SiLU gate + multiply up (parallel)
            {
                int chunk7 = (n_ff + nt - 1) / nt;
                int s7 = tid * chunk7, e7 = s7 + chunk7;
                if (e7 > n_ff) e7 = n_ff;
                for (int i = s7; i < e7; i++) gate[i] = gate[i] / (1.0f + expf(-gate[i]));
                for (int i = s7; i < e7; i++) up[i] *= gate[i];
            }
            pthread_barrier_wait(&m->tp->barrier);

            // FFN down matmul + residual (parallel rows)
            if (l->wdown) {
                int chunk8 = (n_embd + nt - 1) / nt;
                int s8 = tid * chunk8, e8 = s8 + chunk8;
                if (e8 > n_embd) e8 = n_embd;
                const float *wd_d = (const float *)l->wdown->data;
                float *ffn_out = temp + n_embd + n_ff * 2; // past gate+up
                for (int i = s8; i < e8; i++) {
                    float sum = 0.0f;
                    for (int j = 0; j < n_ff; j++) sum += wd_d[i * n_ff + j] * up[j];
                    ffn_out[i] = sum;
                }
                for (int i = s8; i < e8; i++) x[t * n_embd + i] += ffn_out[i];
            }
            pthread_barrier_wait(&m->tp->barrier);
        }
    }

    // --- Output norm + projection (thread 0) ---
    if (tid == 0) {
        int last = n_tokens - 1;
        rms_norm(x + last * n_embd, x + last * n_embd, n_embd, m->eps);
        for (int i = 0; i < n_embd; i++) x[last * n_embd + i] *= m->output_norm_w[i];

        if (m->output_w)
            matmul_f32(ctx->logits, (const float *)m->output_w->data, x + last * n_embd, m->n_vocab, 1, n_embd);
        else if (m->tok_embd)
            matmul_f32(ctx->logits, (const float *)m->tok_embd->data, x + last * n_embd, m->n_vocab, 1, n_embd);
    }
}
