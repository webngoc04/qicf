#ifndef OLLASM_MODEL_H
#define OLLASM_MODEL_H

#include "ollasm-types.h"
#include "ollasm-tensor.h"
#include <stdint.h>
#include <stdbool.h>
#include <pthread.h>

#define OLM_MAX_LAYERS 256
#define OLM_MAX_THREADS 128

struct olm_model_layer {
    float *attn_norm_w;
    float *ffn_norm_w;

    struct olm_tensor *wq;
    struct olm_tensor *wk;
    struct olm_tensor *wv;
    struct olm_tensor *wo;

    struct olm_tensor *wgate;
    struct olm_tensor *wup;
    struct olm_tensor *wdown;
};

struct olm_kv_cache {
    float *k;
    float *v;
    int n_alloc;
};

struct olm_threadpool {
    int n_threads;
    int stop;
    pthread_t workers[OLM_MAX_THREADS - 1];
    pthread_barrier_t init_barrier;
    pthread_barrier_t barrier;
    pthread_barrier_t barrier2;
    float *scratch;
    int scratch_size;

    struct olm_model *model;
    const int *tokens;
    int n_tokens;
    int n_past;
    float *logits;
};

struct olm_model {
    int n_layers;
    int n_embd;
    int n_head;
    int n_head_kv;
    int n_ctx;
    int n_vocab;
    float eps;
    float rope_freq_base;
    int rope_dim;

    struct olm_tensor *tok_embd;
    struct olm_model_layer layers[OLM_MAX_LAYERS];
    float *output_norm_w;
    struct olm_tensor *output_w;

    struct olm_kv_cache kv_cache;

    float *scratch;
    int scratch_size;

    int n_threads;
    struct olm_threadpool *tp;
};

struct olm_model *olm_model_load(const char *path);
void olm_model_free(struct olm_model *m);
int olm_model_eval(struct olm_model *m, const int *tokens, int n_tokens, int n_past, float *logits);
void olm_model_set_n_threads(struct olm_model *m, int n_threads);

#endif
