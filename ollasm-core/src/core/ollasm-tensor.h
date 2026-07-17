#ifndef OLLASM_TENSOR_H
#define OLLASM_TENSOR_H

#include "ollasm-types.h"
#include <stddef.h>
#include <stdbool.h>

#define OLM_MAX_DIMS 4
#define OLM_MAX_NAME 64

enum olm_op {
    OLM_OP_NONE,
    OLM_OP_ADD,
    OLM_OP_MUL,
    OLM_OP_MATMUL,
    OLM_OP_RMS_NORM,
    OLM_OP_LAYER_NORM,
    OLM_OP_SOFTMAX,
    OLM_OP_SILU,
    OLM_OP_RELU,
    OLM_OP_GELU,
    OLM_OP_ROPE,
    OLM_OP_ATTENTION,
    OLM_OP_RESHAPE,
    OLM_OP_VIEW,
    OLM_OP_CPY,
    OLM_OP_CONT,
    OLM_OP_SUM,
    OLM_OP_SCALE,
    OLM_OP_SOFT_CAP,
    OLM_OP_FLASH_ATTN,
    OLM_OP_CROSS_ENTROPY,
    OLM_OP_ROTARY,
    OLM_OP_COUNT
};

struct olm_tensor {
    char name[OLM_MAX_NAME];
    enum olm_type type;
    enum olm_op op;
    int64_t ne[OLM_MAX_DIMS];
    size_t nb[OLM_MAX_DIMS];
    void *data;
    int64_t n_dims;
    size_t n_bytes;
    bool is_quantized;
    struct olm_tensor *src[2];
    struct olm_tensor *view_src;
};

struct olm_graph {
    struct olm_tensor **nodes;
    int n_nodes;
    int capacity;
    struct olm_tensor **inputs;
    int n_inputs;
    struct olm_tensor *output;
};

struct olm_tensor *olm_tensor_alloc(enum olm_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3);
struct olm_tensor *olm_tensor_alloc_1d(enum olm_type type, int64_t ne0);
struct olm_tensor *olm_tensor_alloc_2d(enum olm_type type, int64_t ne0, int64_t ne1);
void olm_tensor_free(struct olm_tensor *t);
void olm_tensor_set_name(struct olm_tensor *t, const char *name);
size_t olm_tensor_nbytes(const struct olm_tensor *t);
int64_t olm_tensor_nelements(const struct olm_tensor *t);

struct olm_graph *olm_graph_alloc(int capacity);
void olm_graph_free(struct olm_graph *g);
void olm_graph_add(struct olm_graph *g, struct olm_tensor *t);
struct olm_graph *olm_graph_build_llama(int n_layers, int n_embd, int n_head, int n_ctx, enum olm_type wtype);

// Forward ops
void olm_op_rms_norm(struct olm_tensor *dst, const struct olm_tensor *src, float eps);
void olm_op_rope(struct olm_tensor *dst, const struct olm_tensor *src, int n_dims, int mode, int n_ctx);
void olm_op_softmax(struct olm_tensor *dst, const struct olm_tensor *src);
void olm_op_silu(struct olm_tensor *dst, const struct olm_tensor *src);
void olm_op_add(struct olm_tensor *dst, const struct olm_tensor *a, const struct olm_tensor *b);
void olm_op_mul(struct olm_tensor *dst, const struct olm_tensor *a, const struct olm_tensor *b);
void olm_op_scale(struct olm_tensor *dst, const struct olm_tensor *src, float s);
void olm_op_matmul(struct olm_tensor *dst, const struct olm_tensor *a, const struct olm_tensor *b);
void olm_op_mul_mat_vec(struct olm_tensor *dst, const struct olm_tensor *a, const struct olm_tensor *b);
void olm_op_cpy(struct olm_tensor *dst, const struct olm_tensor *src);
void olm_op_view(struct olm_tensor *dst, const struct olm_tensor *src, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3);
void olm_op_reshape(struct olm_tensor *dst, const struct olm_tensor *src, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3);
void olm_op_attention(struct olm_tensor *dst, const struct olm_tensor *q, const struct olm_tensor *k, const struct olm_tensor *v);
void olm_op_flash_attn(struct olm_tensor *dst, const struct olm_tensor *q, const struct olm_tensor *k, const struct olm_tensor *v, float softmax_scale, bool is_causal);

// SIMD dispatch
typedef void (*olm_matmul_fn_t)(float *dst, const float *a, const float *b, int m, int n, int k);
typedef void (*olm_rms_norm_fn_t)(float *dst, const float *src, int n, float eps);
typedef float (*olm_vec_dot_q4_0_q8_0_fn_t)(int n, const void *x, const void *y);
extern olm_matmul_fn_t olm_matmul_fn;
extern olm_rms_norm_fn_t olm_rms_norm_fn;
extern olm_vec_dot_q4_0_q8_0_fn_t olm_vec_dot_q4_0_q8_0_fn;

// Initialization: auto-detect CPU features and set dispatch pointers
void olm_init(void);

#endif
