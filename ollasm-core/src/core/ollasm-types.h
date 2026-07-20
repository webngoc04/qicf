#ifndef OLLASM_TYPES_H
#define OLLASM_TYPES_H

#define OLLASM_COMMON_DECL_C
#define OLLASM_COMMON_DECL_GLSL
#define OLLASM_COMMON_DECL_RUST

#define OLLASM_SUPER_BLOCK_SIZE 256
#define OLM_SCALE_SIZE 12

#include <stdint.h>

typedef uint16_t olm_half;
typedef uint32_t olm_half2;

#if defined(__cplusplus)
#define OLLASM_AGGR_U data
#define OLLASM_AGGR_S data
#else
#define OLLASM_AGGR_U
#define OLLASM_AGGR_S
#endif

#define OL_EXTENSION __extension__

enum olm_type {
    OLM_TYPE_F32  = 0,
    OLM_TYPE_F16  = 1,
    OLM_TYPE_BF16 = 2,
    OLM_TYPE_Q4_0 = 3,
    OLM_TYPE_Q4_1 = 4,
    OLM_TYPE_Q5_0 = 5,
    OLM_TYPE_Q5_1 = 6,
    OLM_TYPE_Q8_0 = 7,
    OLM_TYPE_Q8_1 = 8,
    OLM_TYPE_Q2_K = 9,
    OLM_TYPE_Q3_K = 10,
    OLM_TYPE_Q4_K = 11,
    OLM_TYPE_Q5_K = 12,
    OLM_TYPE_Q6_K = 13,
    OLM_TYPE_Q8_K = 14,
    OLM_TYPE_IQ2_XXS = 15,
    OLM_TYPE_IQ2_XS  = 16,
    OLM_TYPE_IQ2_S   = 17,
    OLM_TYPE_IQ3_XXS = 18,
    OLM_TYPE_IQ1_S   = 19,
    OLM_TYPE_IQ1_M   = 20,
    OLM_TYPE_IQ4_NL  = 21,
    OLM_TYPE_IQ4_XS  = 22,
    OLM_TYPE_IQ3_S   = 23,
    OLM_TYPE_TQ1_0   = 24,
    OLM_TYPE_TQ2_0   = 25,
    OLM_TYPE_MXFP4   = 26,
    OLM_TYPE_NVFP4   = 27,
    OLM_TYPE_Q1_0    = 28,
    OLM_TYPE_Q2_0    = 29,
    OLM_TYPE_COUNT
};

#define OLM_MAX_DIMS 4

// Block type definitions

// Q1_0: 1 bit, 128 elements, 1.0625 bpw + 16-bit scale
#define OLM_QK1_0 128
typedef struct {
    olm_half d;
    uint8_t qs[OLM_QK1_0 / 8];
} olm_block_q1_0;

// Q2_0: 2 bit, 64 elements, 2.25 bpw + 16-bit scale
#define OLM_QK2_0 64
typedef struct {
    olm_half d;
    uint8_t qs[OLM_QK2_0 / 4];
} olm_block_q2_0;

// Q4_0: 4 bit, 32 elements, 4.5 bpw + 16-bit scale
#define OLM_QK4_0 32
typedef struct {
    olm_half d;
    uint8_t qs[OLM_QK4_0 / 2];
} olm_block_q4_0;

// Q4_1: 4 bit + min, 32 elements, 5.0 bpw
#define OLM_QK4_1 32
typedef struct {
    OL_EXTENSION union {
        struct { olm_half d; olm_half m; } OLLASM_AGGR_S;
        olm_half2 dm;
    } OLLASM_AGGR_U;
    uint8_t qs[OLM_QK4_1 / 2];
} olm_block_q4_1;

// Q5_0: 5 bit, 32 elements, 5.5 bpw
#define OLM_QK5_0 32
typedef struct {
    olm_half d;
    uint8_t qh[4];
    uint8_t qs[OLM_QK5_0 / 2];
} olm_block_q5_0;

// Q5_1: 5 bit + min, 32 elements, 6.0 bpw
#define OLM_QK5_1 32
typedef struct {
    OL_EXTENSION union {
        struct { olm_half d; olm_half m; } OLLASM_AGGR_S;
        olm_half2 dm;
    } OLLASM_AGGR_U;
    uint8_t qh[4];
    uint8_t qs[OLM_QK5_1 / 2];
} olm_block_q5_1;

// Q8_0: 8 bit, 32 elements, 9.5 bpw
#define OLM_QK8_0 32
typedef struct {
    olm_half d;
    int8_t  qs[OLM_QK8_0];
} olm_block_q8_0;

// Q8_1: 8 bit with sum
#define OLM_QK8_1 32
typedef struct {
    OL_EXTENSION union {
        struct { olm_half d; olm_half s; } OLLASM_AGGR_S;
        olm_half2 ds;
    } OLLASM_AGGR_U;
    int8_t qs[OLM_QK8_1];
} olm_block_q8_1;

// Super-block: K-quants (256 elements per super-block)

#define OLM_QK_K 256

// Q2_K: 2-bit super-block, 16 sub-blocks of 16, 2.625 bpw
typedef struct {
    uint8_t scales[OLM_QK_K / 16];
    uint8_t qs[OLM_QK_K / 4];
    OL_EXTENSION union {
        struct { olm_half d; olm_half dmin; } OLLASM_AGGR_S;
        olm_half2 dm;
    } OLLASM_AGGR_U;
} olm_block_q2_K;

// Q3_K: 3-bit super-block, 3.4375 bpw
typedef struct {
    uint8_t hmask[OLM_QK_K / 8];
    uint8_t qs[OLM_QK_K / 4];
    uint8_t scales[12];
    olm_half d;
} olm_block_q3_K;

// Q4_K: 4-bit super-block, 8 sub-blocks of 32, 4.5 bpw
typedef struct {
    OL_EXTENSION union {
        struct { olm_half d; olm_half dmin; } OLLASM_AGGR_S;
        olm_half2 dm;
    } OLLASM_AGGR_U;
    uint8_t scales[12];
    uint8_t qs[OLM_QK_K / 2];
} olm_block_q4_K;

// Q5_K: 5-bit super-block, 5.5 bpw
typedef struct {
    OL_EXTENSION union {
        struct { olm_half d; olm_half dmin; } OLLASM_AGGR_S;
        olm_half2 dm;
    } OLLASM_AGGR_U;
    uint8_t scales[12];
    uint8_t qh[OLM_QK_K / 8];
    uint8_t qs[OLM_QK_K / 2];
} olm_block_q5_K;

// Q6_K: 6-bit super-block, 6.5625 bpw
// WARNING: d must be FIRST to match GGUF/ggml binary layout
typedef struct {
    olm_half d;
    uint8_t ql[OLM_QK_K / 2];
    uint8_t qh[OLM_QK_K / 4];
    int8_t  scales[OLM_QK_K / 16];
} olm_block_q6_K;

// Intermediate Q8_K for dot products
typedef struct {
    float   d;
    int8_t  qs[OLM_QK_K];
    int16_t bsums[OLM_QK_K / 16];
} olm_block_q8_K;

// IQ2_XXS: 2.0625 bpw importance-aware
typedef struct {
    olm_half d;
    uint16_t qs[OLM_QK_K / 8];
} olm_block_iq2_xxs;

// IQ2_XS: 2.3125 bpw
typedef struct {
    olm_half d;
    uint16_t qs[OLM_QK_K / 8];
    uint8_t  scales[OLM_QK_K / 32];
} olm_block_iq2_xs;

// IQ2_S: 2.5625 bpw
typedef struct {
    olm_half d;
    uint8_t qs[OLM_QK_K / 4];
    uint8_t qh[OLM_QK_K / 32];
    uint8_t scales[OLM_QK_K / 32];
} olm_block_iq2_s;

// IQ3_XXS: 3.0625 bpw
typedef struct {
    olm_half d;
    uint8_t qs[3 * OLM_QK_K / 8];
} olm_block_iq3_xxs;

// IQ3_S: 3.4375 bpw
#define OLM_IQ3S_N_SCALE OLM_QK_K / 64
typedef struct {
    olm_half d;
    uint8_t qs[OLM_QK_K / 4];
    uint8_t qh[OLM_QK_K / 32];
    uint8_t signs[OLM_QK_K / 8];
    uint8_t scales[OLM_IQ3S_N_SCALE];
} olm_block_iq3_s;

// IQ1_S: 1.5625 bpw
typedef struct {
    olm_half d;
    uint8_t  qs[OLM_QK_K / 8];
    uint16_t qh[OLM_QK_K / 32];
} olm_block_iq1_s;

// IQ1_M: 1.75 bpw
typedef struct {
    uint8_t qs[OLM_QK_K / 8];
    uint8_t qh[OLM_QK_K / 16];
    uint8_t scales[OLM_QK_K / 32];
} olm_block_iq1_m;

typedef union {
    olm_half f16;
    uint16_t u16;
} olm_iq1m_scale_t;

// IQ4_NL: 4-bit non-linear
#define OLM_QK4_NL 32
typedef struct {
    olm_half d;
    uint8_t qs[OLM_QK4_NL / 2];
} olm_block_iq4_nl;

// IQ4_XS: 4-bit super-block
typedef struct {
    olm_half d;
    uint16_t scales_h;
    uint8_t  scales_l[OLM_QK_K / 64];
    uint8_t  qs[OLM_QK_K / 2];
} olm_block_iq4_xs;

// Ternary: TQ1_0 (1.6875 bpw)
typedef struct {
    uint8_t qs[(OLM_QK_K - 4 * OLM_QK_K / 64) / 5];
    uint8_t qh[OLM_QK_K / 64];
    olm_half d;
} olm_block_tq1_0;

// Ternary: TQ2_0 (2.0625 bpw)
typedef struct {
    uint8_t qs[OLM_QK_K / 4];
    olm_half d;
} olm_block_tq2_0;

// MXFP4: 4-bit micro-scaling
typedef struct {
    uint8_t e;
    uint8_t qs[32 / 2];
} olm_block_mxfp4;

// NVFP4: NVIDIA FP4
typedef struct {
    uint8_t d[64 / 16];
    uint8_t qs[64 / 2];
} olm_block_nvfp4;

// FP16
typedef struct {
    olm_half d;
} olm_block_f16;

// BF16
typedef struct {
    uint16_t d;
} olm_block_bf16;

#endif
