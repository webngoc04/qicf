#include "ollasm-quants.h"
#include <math.h>
#include <string.h>
#include <assert.h>
#include <float.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

static inline uint32_t fp32_to_bits(float f) {
    union { float f; uint32_t u; } u = { .f = f };
    return u.u;
}

static inline float fp32_from_bits(uint32_t u) {
    union { uint32_t u; float f; } uu = { .u = u };
    return uu.f;
}

static inline uint16_t olm_fp32_to_fp16(float f) {
    const float scale_to_inf = fp32_from_bits(0x77800000);
    const float scale_to_zero = fp32_from_bits(0x08800000);
    float base = (fabsf(f) * scale_to_inf) * scale_to_zero;
    const uint32_t w = fp32_to_bits(f);
    const uint32_t shl1_w = w + w;
    const uint32_t sign = w & 0x80000000;
    uint32_t bias = shl1_w & 0xFF000000;
    if (bias < 0x71000000) bias = 0x71000000;
    base = fp32_from_bits((bias >> 1) + 0x07800000) + base;
    const uint32_t bits = fp32_to_bits(base);
    const uint32_t exp_bits = (bits >> 13) & 0x00007C00;
    const uint32_t mantissa_bits = bits & 0x00000FFF;
    const uint32_t nonsign = exp_bits + mantissa_bits;
    return (sign >> 16) | (shl1_w > 0xFF000000 ? 0x7E00 : nonsign);
}

static inline float olm_fp16_to_fp32(uint16_t h) {
    const uint32_t w = (uint32_t)h << 16;
    const uint32_t sign = w >> 31;
    const uint32_t exp16 = (w >> 26) & 0x1F;
    const uint32_t mant = (w >> 16) & 0x03FF;
    uint32_t f32;
    if (exp16 == 0) {
        int e = -14;
        uint32_t m = mant;
        while ((m & 0x0400) == 0 && e > -24) { m <<= 1; e--; }
        m &= 0x03FF;
        f32 = (sign << 31) | ((e + 127) << 23) | (m << 13);
    } else if (exp16 == 31) {
        f32 = (sign << 31) | 0x7F800000 | (mant << 13);
    } else {
        f32 = (sign << 31) | ((exp16 + 112) << 23) | (mant << 13);
    }
    return fp32_from_bits(f32);
}

#define OLM_FP32_TO_FP16(x) olm_fp32_to_fp16(x)
#define OLM_FP16_TO_FP32(x) olm_fp16_to_fp32(x)

// Q4_0: symmetric 4-bit quantization, 32 elements per block
void quantize_row_q4_0_ref(const float *x, olm_block_q4_0 *y, int64_t k) {
    const int qk = OLM_QK4_0;
    assert(k % qk == 0);
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        float amax = 0.0f, max = 0.0f;
        for (int j = 0; j < qk; j++) {
            const float v = x[i*qk + j];
            if (amax < fabsf(v)) { amax = fabsf(v); max = v; }
        }
        const float d = max / -8;
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = OLM_FP32_TO_FP16(d);
        for (int j = 0; j < qk/2; ++j) {
            const float x0 = x[i*qk + 0    + j]*id;
            const float x1 = x[i*qk + qk/2 + j]*id;
            const uint8_t xi0 = MIN(15, (int8_t)(x0 + 8.5f));
            const uint8_t xi1 = MIN(15, (int8_t)(x1 + 8.5f));
            y[i].qs[j] = xi0 | (xi1 << 4);
        }
    }
}

void dequantize_row_q4_0(const olm_block_q4_0 *x, float *y, int64_t k) {
    const int qk = OLM_QK4_0;
    assert(k % qk == 0);
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        const float d = OLM_FP16_TO_FP32(x[i].d);
        for (int j = 0; j < qk/2; ++j) {
            const int x0 = (x[i].qs[j] & 0x0F) - 8;
            const int x1 = (x[i].qs[j] >>   4) - 8;
            y[i*qk + j + 0   ] = x0*d;
            y[i*qk + j + qk/2] = x1*d;
        }
    }
}

// Q4_1: asymmetric 4-bit quantization with min, 32 elements per block
void quantize_row_q4_1_ref(const float *x, olm_block_q4_1 *y, int64_t k) {
    const int qk = OLM_QK4_1;
    assert(k % qk == 0);
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        float min = FLT_MAX, max = -FLT_MAX;
        for (int j = 0; j < qk; j++) {
            const float v = x[i*qk + j];
            if (v < min) min = v;
            if (v > max) max = v;
        }
        const float d = (max - min) / 15.0f;
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = OLM_FP32_TO_FP16(d);
        y[i].m = OLM_FP32_TO_FP16(min);
        for (int j = 0; j < qk/2; ++j) {
            const float x0 = (x[i*qk + 0    + j] - min)*id;
            const float x1 = (x[i*qk + qk/2 + j] - min)*id;
            const uint8_t xi0 = MIN(15, (int8_t)(x0 + 0.5f));
            const uint8_t xi1 = MIN(15, (int8_t)(x1 + 0.5f));
            y[i].qs[j] = xi0 | (xi1 << 4);
        }
    }
}

void dequantize_row_q4_1(const olm_block_q4_1 *x, float *y, int64_t k) {
    const int qk = OLM_QK4_1;
    assert(k % qk == 0);
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        const float d = OLM_FP16_TO_FP32(x[i].d);
        const float m = OLM_FP16_TO_FP32(x[i].m);
        for (int j = 0; j < qk/2; ++j) {
            const int x0 = (x[i].qs[j] & 0x0F);
            const int x1 = (x[i].qs[j] >>   4);
            y[i*qk + j + 0   ] = x0*d + m;
            y[i*qk + j + qk/2] = x1*d + m;
        }
    }
}

// Q5_0: symmetric 5-bit, 32 elements per block
void quantize_row_q5_0_ref(const float *x, olm_block_q5_0 *y, int64_t k) {
    const int qk = OLM_QK5_0;
    assert(k % qk == 0);
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        float amax = 0.0f, max = 0.0f;
        for (int j = 0; j < qk; j++) {
            const float v = x[i*qk + j];
            if (amax < fabsf(v)) { amax = fabsf(v); max = v; }
        }
        const float d = max / -16;
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = OLM_FP32_TO_FP16(d);
        uint32_t qh = 0;
        for (int j = 0; j < qk; ++j) {
            const float xv = x[i*qk + j]*id;
            const uint8_t xi = MIN(31, (int8_t)(xv + 16.5f));
            y[i].qs[j/2] &= ~(0xF << (4*(j%2)));
            y[i].qs[j/2] |= (xi & 0xF) << (4*(j%2));
            qh |= ((xi >> 4) & 1) << j;
        }
        memcpy(y[i].qh, &qh, sizeof(qh));
    }
}

void dequantize_row_q5_0(const olm_block_q5_0 *x, float *y, int64_t k) {
    const int qk = OLM_QK5_0;
    assert(k % qk == 0);
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        const float d = OLM_FP16_TO_FP32(x[i].d);
        uint32_t qh;
        memcpy(&qh, x[i].qh, sizeof(qh));
        for (int j = 0; j < qk; ++j) {
            const uint8_t xi = (x[i].qs[j/2] >> (4*(j%2))) & 0xF;
            const uint8_t xh = (qh >> j) & 1;
            y[i*qk + j] = d * ((int8_t)((xi | (xh << 4)) - 16));
        }
    }
}

// Q5_1: asymmetric 5-bit with min, 32 elements per block
void quantize_row_q5_1_ref(const float *x, olm_block_q5_1 *y, int64_t k) {
    const int qk = OLM_QK5_1;
    assert(k % qk == 0);
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        float min = FLT_MAX, max = -FLT_MAX;
        for (int j = 0; j < qk; j++) {
            const float v = x[i*qk + j];
            if (v < min) min = v;
            if (v > max) max = v;
        }
        const float d = (max - min) / 31.0f;
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = OLM_FP32_TO_FP16(d);
        y[i].m = OLM_FP32_TO_FP16(min);
        uint32_t qh = 0;
        for (int j = 0; j < qk; ++j) {
            const float xv = (x[i*qk + j] - min)*id;
            const uint8_t xi = MIN(31, (int8_t)(xv + 0.5f));
            y[i].qs[j/2] &= ~(0xF << (4*(j%2)));
            y[i].qs[j/2] |= (xi & 0xF) << (4*(j%2));
            qh |= ((xi >> 4) & 1) << j;
        }
        memcpy(y[i].qh, &qh, sizeof(qh));
    }
}

void dequantize_row_q5_1(const olm_block_q5_1 *x, float *y, int64_t k) {
    const int qk = OLM_QK5_1;
    assert(k % qk == 0);
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        const float d = OLM_FP16_TO_FP32(x[i].d);
        const float m = OLM_FP16_TO_FP32(x[i].m);
        uint32_t qh;
        memcpy(&qh, x[i].qh, sizeof(qh));
        for (int j = 0; j < qk; ++j) {
            const uint8_t xi = (x[i].qs[j/2] >> (4*(j%2))) & 0xF;
            const uint8_t xh = (qh >> j) & 1;
            y[i*qk + j] = d * (xi | (xh << 4)) + m;
        }
    }
}

// Q8_0: symmetric 8-bit, 32 elements per block
void quantize_row_q8_0_ref(const float *x, olm_block_q8_0 *y, int64_t k) {
    const int qk = OLM_QK8_0;
    assert(k % qk == 0);
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        float amax = 0.0f;
        for (int j = 0; j < qk; j++) {
            const float v = x[i*qk + j];
            if (amax < fabsf(v)) amax = fabsf(v);
        }
        const float d = amax / 127.0f;
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = OLM_FP32_TO_FP16(d);
        for (int j = 0; j < qk; ++j) {
            y[i].qs[j] = roundf(x[i*qk + j] * id);
        }
    }
}

void dequantize_row_q8_0(const olm_block_q8_0 *x, float *y, int64_t k) {
    const int qk = OLM_QK8_0;
    assert(k % qk == 0);
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        const float d = OLM_FP16_TO_FP32(x[i].d);
        for (int j = 0; j < qk; ++j) {
            y[i*qk + j] = x[i].qs[j] * d;
        }
    }
}

// Q2_K: 2-bit K-quant, 256 elements per super-block
void quantize_row_q2_K_ref(const float *x, olm_block_q2_K *y, int64_t k) {
    assert(k % OLM_QK_K == 0);
    const int nb = k / OLM_QK_K;
    for (int i = 0; i < nb; i++) {
        const float *x_row = x + i * OLM_QK_K;
        float min_val = FLT_MAX, max_val = -FLT_MAX;
        float sub_min[16], sub_max[16];
        for (int j = 0; j < 16; j++) {
            sub_min[j] = FLT_MAX;
            sub_max[j] = -FLT_MAX;
            for (int l = 0; l < 16; l++) {
                const float v = x_row[j*16 + l];
                if (v < sub_min[j]) sub_min[j] = v;
                if (v > sub_max[j]) sub_max[j] = v;
                if (v < min_val) min_val = v;
                if (v > max_val) max_val = v;
            }
        }
        const float d = (max_val - min_val) / 2.0f;
        const float dmin = min_val;
        y[i].d = OLM_FP32_TO_FP16(d);
        y[i].dmin = OLM_FP32_TO_FP16(dmin);
        memset(y[i].scales, 0, OLM_QK_K/16);
        memset(y[i].qs, 0, OLM_QK_K/4);
        for (int j = 0; j < 16; j++) {
            const float dsub = (sub_max[j] - sub_min[j]) / 2.0f;
            const float idsub = dsub ? 1.0f/dsub : 0.0f;
            int scale = (int)((dsub / d) * 16);
            if (scale < 0) scale = 0;
            if (scale > 15) scale = 15;
            y[i].scales[j] = scale | ((int)((-sub_min[j] / dmin) * 16) << 4);
            for (int l = 0; l < 16; l++) {
                const float v = x_row[j*16 + l];
                int q = (int)((v - sub_min[j]) * idsub + 0.5f);
                if (q < 0) q = 0;
                if (q > 3) q = 3;
                y[i].qs[j*4 + l/4] |= (q & 3) << (2*(l%4));
            }
        }
    }
}

void dequantize_row_q2_K(const olm_block_q2_K *x, float *y, int64_t k) {
    assert(k % OLM_QK_K == 0);
    const int nb = k / OLM_QK_K;
    for (int i = 0; i < nb; i++) {
        const float d = OLM_FP16_TO_FP32(x[i].d);
        const float dmin = OLM_FP16_TO_FP32(x[i].dmin);
        for (int j = 0; j < 16; j++) {
            const float s = d * ((x[i].scales[j] & 0xF) - 8);
            const float m = dmin * ((x[i].scales[j] >> 4) - 8);
            for (int l = 0; l < 16; l++) {
                const int q = (x[i].qs[j*4 + l/4] >> (2*(l%4))) & 3;
                y[i*OLM_QK_K + j*16 + l] = q * s + m;
            }
        }
    }
}

// Q3_K: 3-bit K-quant, 256 elements per super-block
void quantize_row_q3_K_ref(const float *x, olm_block_q3_K *y, int64_t k) {
    assert(k % OLM_QK_K == 0);
    const int nb = k / OLM_QK_K;
    for (int i = 0; i < nb; i++) {
        const float *x_row = x + i * OLM_QK_K;
        float amax = 0.0f;
        float sub_amax[16];
        for (int j = 0; j < 16; j++) {
            sub_amax[j] = 0.0f;
            for (int l = 0; l < 16; l++) {
                const float v = fabsf(x_row[j*16 + l]);
                if (v > sub_amax[j]) sub_amax[j] = v;
                if (v > amax) amax = v;
            }
        }
        const float d = amax / 4.0f;
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = OLM_FP32_TO_FP16(d);
        memset(y[i].hmask, 0, OLM_QK_K/8);
        memset(y[i].qs, 0, OLM_QK_K/4);
        memset(y[i].scales, 0, 12);
        for (int j = 0; j < 16; j++) {
            int scale = (int)((sub_amax[j] / d) * 32);
            if (scale < 0) scale = 0;
            if (scale > 63) scale = 63;
            if (j < 12) y[i].scales[j] = scale;
            for (int l = 0; l < 16; l++) {
                const float v = x_row[j*16 + l];
                int q = (int)(v * id + 0.5f);
                int abs_q = abs(q);
                int sign = q < 0 ? 1 : 0;
                if (abs_q > 3) abs_q = 3;
                int bit_index = j*16 + l;
                y[i].qs[bit_index/4] |= ((abs_q & 1) << (2*(bit_index%4)))
                                      | (((abs_q >> 1) & 1) << (2*(bit_index%4) + 1));
                if (sign) y[i].hmask[bit_index/8] |= (1 << (bit_index%8));
            }
        }
    }
}

void dequantize_row_q3_K(const olm_block_q3_K *x, float *y, int64_t k) {
    assert(k % OLM_QK_K == 0);
    const int nb = k / OLM_QK_K;
    for (int i = 0; i < nb; i++) {
        const float d = OLM_FP16_TO_FP32(x[i].d);
        for (int j = 0; j < 16; j++) {
            float scale = d;
            if (j < 12) scale *= (1 + ((x[i].scales[j] & 0x3F) >> 0));
            else if (j == 12) scale *= (1 + ((x[i].scales[0] >> 6) | ((x[i].scales[1] >> 6) << 2) | ((x[i].scales[2] >> 6) << 4)));
            else if (j == 13) scale *= (1 + ((x[i].scales[3] >> 6) | ((x[i].scales[4] >> 6) << 2) | ((x[i].scales[5] >> 6) << 4)));
            else if (j == 14) scale *= (1 + ((x[i].scales[6] >> 6) | ((x[i].scales[7] >> 6) << 2) | ((x[i].scales[8] >> 6) << 4)));
            else if (j == 15) scale *= (1 + ((x[i].scales[9] >> 6) | ((x[i].scales[10] >> 6) << 2) | ((x[i].scales[11] >> 6) << 4)));
            for (int l = 0; l < 16; l++) {
                int bit = j*16 + l;
                int abs_q = (x[i].qs[bit/4] >> (2*(bit%4))) & 3;
                int sign = (x[i].hmask[bit/8] >> (bit%8)) & 1;
                y[i*OLM_QK_K + j*16 + l] = d * (sign ? -abs_q : abs_q);
            }
        }
    }
}

// Q4_K: 4-bit K-quant, 256 elements per super-block
void quantize_row_q4_K_ref(const float *x, olm_block_q4_K *y, int64_t k) {
    assert(k % OLM_QK_K == 0);
    const int nb = k / OLM_QK_K;
    for (int i = 0; i < nb; i++) {
        const float *x_row = x + i * OLM_QK_K;
        float min_val = FLT_MAX, max_val = -FLT_MAX;
        float sub_min[8], sub_max[8];
        for (int j = 0; j < 8; j++) {
            sub_min[j] = FLT_MAX;
            sub_max[j] = -FLT_MAX;
            for (int l = 0; l < 32; l++) {
                const float v = x_row[j*32 + l];
                if (v < sub_min[j]) sub_min[j] = v;
                if (v > sub_max[j]) sub_max[j] = v;
                if (v < min_val) min_val = v;
                if (v > max_val) max_val = v;
            }
        }
        const float d = (max_val - min_val) / 2.0f;
        const float dmin = min_val;
        y[i].d = OLM_FP32_TO_FP16(d);
        y[i].dmin = OLM_FP32_TO_FP16(dmin);
        memset(y[i].scales, 0, OLM_SCALE_SIZE);
        memset(y[i].qs, 0, OLM_QK_K/2);
        for (int j = 0; j < 8; j++) {
            const float dsub = (sub_max[j] - sub_min[j]) / 15.0f;
            const float idsub = dsub ? 1.0f/dsub : 0.0f;
            int smax = (int)((sub_max[j] - min_val) / d);
            int smin = (int)((sub_min[j] - min_val) / d);
            if (smax < 0) smax = 0; if (smax > 15) smax = 15;
            if (smin < 0) smin = 0; if (smin > 15) smin = 15;
            int is = j/2;
            int ip = (j%2)*4;
            y[i].scales[is] |= smax << ip;
            y[i].scales[is] |= smin << (ip + 2);
            for (int l = 0; l < 32; l++) {
                float v = (x_row[j*32 + l] - sub_min[j]) * idsub;
                int q = (int)(v + 0.5f);
                if (q < 0) q = 0;
                if (q > 15) q = 15;
                y[i].qs[j*16 + l/2] |= q << (4*(l%2));
            }
        }
    }
}

void dequantize_row_q4_K(const olm_block_q4_K *x, float *y, int64_t k) {
    assert(k % OLM_QK_K == 0);
    const int nb = k / OLM_QK_K;
    for (int i = 0; i < nb; i++) {
        const float d = OLM_FP16_TO_FP32(x[i].d);
        const float dmin = OLM_FP16_TO_FP32(x[i].dmin);
        for (int j = 0; j < 8; j++) {
            int is = j/2, ip = (j%2)*4;
            int sc = (x[i].scales[is] >> ip) & 0xF;
            int sm = (x[i].scales[is] >> (ip + 2)) & 0xF;
            const float s = d * (sc - 8);
            const float m = dmin * (sm - 8);
            for (int l = 0; l < 32; l++) {
                const int q = (x[i].qs[j*16 + l/2] >> (4*(l%2))) & 0xF;
                y[i*OLM_QK_K + j*32 + l] = q * s + m;
            }
        }
    }
}

// Q8_1: 8-bit with sum for dot products
void quantize_row_q8_1_ref(const float *x, olm_block_q8_1 *y, int64_t k) {
    const int qk = OLM_QK8_1;
    assert(k % qk == 0);
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        float amax = 0.0f, sum = 0.0f;
        for (int j = 0; j < qk; j++) {
            const float v = x[i*qk + j];
            if (amax < fabsf(v)) amax = fabsf(v);
            sum += v;
        }
        const float d = amax / 127.0f;
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = OLM_FP32_TO_FP16(d);
        y[i].s = OLM_FP32_TO_FP16(d * sum * id);
        for (int j = 0; j < qk; ++j) {
            y[i].qs[j] = roundf(x[i*qk + j] * id);
        }
    }
}

void dequantize_row_q8_K(const olm_block_q8_K *x, float *y, int64_t k) {
    assert(k % OLM_QK_K == 0);
    const int nb = k / OLM_QK_K;
    for (int i = 0; i < nb; i++) {
        for (int j = 0; j < OLM_QK_K; ++j) {
            y[i*OLM_QK_K + j] = x[i].qs[j] * x[i].d;
        }
    }
}

void quantize_row_q8_K_ref(const float *x, olm_block_q8_K *y, int64_t k) {
    assert(k % OLM_QK_K == 0);
    const int nb = k / OLM_QK_K;
    for (int i = 0; i < nb; i++) {
        float amax = 0.0f;
        for (int j = 0; j < OLM_QK_K; j++) {
            const float v = fabsf(x[i*OLM_QK_K + j]);
            if (v > amax) amax = v;
        }
        const float d = amax / 127.0f;
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = d;
        int32_t sum[OLM_QK_K/16] = {0};
        for (int j = 0; j < OLM_QK_K; ++j) {
            int8_t q = roundf(x[i*OLM_QK_K + j] * id);
            y[i].qs[j] = q;
            sum[j/16] += q;
        }
        for (int j = 0; j < OLM_QK_K/16; ++j) {
            y[i].bsums[j] = sum[j];
        }
    }
}

// Q5_K: 5-bit K-quant, 256 elements
void quantize_row_q5_K_ref(const float *x, olm_block_q5_K *y, int64_t k) {
    assert(k % OLM_QK_K == 0);
    const int nb = k / OLM_QK_K;
    for (int i = 0; i < nb; i++) {
        const float *x_row = x + i * OLM_QK_K;
        float min_val = FLT_MAX, max_val = -FLT_MAX;
        float sub_min[8], sub_max[8];
        for (int j = 0; j < 8; j++) {
            sub_min[j] = FLT_MAX; sub_max[j] = -FLT_MAX;
            for (int l = 0; l < 32; l++) {
                const float v = x_row[j*32 + l];
                if (v < sub_min[j]) sub_min[j] = v;
                if (v > sub_max[j]) sub_max[j] = v;
                if (v < min_val) min_val = v;
                if (v > max_val) max_val = v;
            }
        }
        const float d = (max_val - min_val) / 2.0f;
        const float dmin = min_val;
        y[i].d = OLM_FP32_TO_FP16(d);
        y[i].dmin = OLM_FP32_TO_FP16(dmin);
        memset(y[i].scales, 0, OLM_SCALE_SIZE);
        memset(y[i].qh, 0, OLM_QK_K/8);
        memset(y[i].qs, 0, OLM_QK_K/2);
        for (int j = 0; j < 8; j++) {
            const float dsub = (sub_max[j] - sub_min[j]) / 31.0f;
            const float idsub = dsub ? 1.0f/dsub : 0.0f;
            int smax = (int)((sub_max[j] - min_val) / d);
            int smin = (int)((sub_min[j] - min_val) / d);
            if (smax < 0) smax = 0; if (smax > 15) smax = 15;
            if (smin < 0) smin = 0; if (smin > 15) smin = 15;
            int is = j/2, ip = (j%2)*4;
            y[i].scales[is] |= smax << ip;
            y[i].scales[is] |= smin << (ip + 2);
            for (int l = 0; l < 32; l++) {
                float v = (x_row[j*32 + l] - sub_min[j]) * idsub;
                int q = (int)(v + 0.5f);
                if (q < 0) q = 0; if (q > 31) q = 31;
                y[i].qs[j*16 + l/2] |= (q & 0xF) << (4*(l%2));
                if (q >> 4) y[i].qh[j*4 + l/8] |= (1 << (l%8));
            }
        }
    }
}

void dequantize_row_q5_K(const olm_block_q5_K *x, float *y, int64_t k) {
    assert(k % OLM_QK_K == 0);
    const int nb = k / OLM_QK_K;
    for (int i = 0; i < nb; i++) {
        const float d = OLM_FP16_TO_FP32(x[i].d);
        const float dmin = OLM_FP16_TO_FP32(x[i].dmin);
        for (int j = 0; j < 8; j++) {
            int is = j/2, ip = (j%2)*4;
            int sc = (x[i].scales[is] >> ip) & 0xF;
            int sm = (x[i].scales[is] >> (ip + 2)) & 0xF;
            const float s = d * (sc - 8);
            const float m = dmin * (sm - 8);
            for (int l = 0; l < 32; l++) {
                int q = (x[i].qs[j*16 + l/2] >> (4*(l%2))) & 0xF;
                if (x[i].qh[j*4 + l/8] & (1 << (l%8))) q |= 16;
                y[i*OLM_QK_K + j*32 + l] = q * s + m;
            }
        }
    }
}

// Q6_K: 6-bit K-quant, 256 elements
void quantize_row_q6_K_ref(const float *x, olm_block_q6_K *y, int64_t k) {
    assert(k % OLM_QK_K == 0);
    const int nb = k / OLM_QK_K;
    for (int i = 0; i < nb; i++) {
        const float *x_row = x + i * OLM_QK_K;
        float amax = 0.0f;
        float sub_amax[16];
        for (int j = 0; j < 16; j++) {
            sub_amax[j] = 0;
            for (int l = 0; l < 16; l++) {
                const float v = fabsf(x_row[j*16 + l]);
                if (v > sub_amax[j]) sub_amax[j] = v;
                if (v > amax) amax = v;
            }
        }
        const float d = amax / 32.0f;
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = OLM_FP32_TO_FP16(d);
        memset(y[i].ql, 0, OLM_QK_K/2);
        memset(y[i].qh, 0, OLM_QK_K/4);
        for (int j = 0; j < 16; j++) {
            int scale = (int)(sub_amax[j] / d);
            if (scale < -32) scale = -32;
            if (scale > 31) scale = 31;
            y[i].scales[j] = scale;
            for (int l = 0; l < 16; l++) {
                int q = (int)(x_row[j*16 + l] * id + 0.5f);
                if (q < -32) q = -32; if (q > 31) q = 31;
                int abs_q = q < 0 ? -q : q;
                int sign = q < 0 ? 1 : 0;
                int bit = j*16 + l;
                y[i].ql[bit/2] |= (abs_q & 0xF) << (4*(bit%2));
                if (abs_q >> 4) y[i].qh[bit/4] |= (1 << (2*(bit%4)));
                if (sign) y[i].qh[bit/4] |= (2 << (2*(bit%4)));
            }
        }
    }
}

void dequantize_row_q6_K(const olm_block_q6_K *x, float *y, int64_t k) {
    assert(k % OLM_QK_K == 0);
    const int nb = k / OLM_QK_K;
    for (int i = 0; i < nb; i++) {
        const float d = OLM_FP16_TO_FP32(x[i].d);
        for (int j = 0; j < OLM_QK_K; ++j) {
            int ql = (x[i].ql[j/2] >> (4*(j%2))) & 0xF;
            int qh = (x[i].qh[j/4] >> (2*(j%4))) & 0x3;
            int q = (ql | (qh << 4)) & 0x3F;
            if (q >= 32) q -= 64;
            y[i*OLM_QK_K + j] = d * q;
        }
    }
}

// Q1_0: 1-bit, 128 elements
void quantize_row_q1_0_ref(const float *x, olm_block_q1_0 *y, int64_t k) {
    const int qk = OLM_QK1_0;
    assert(k % qk == 0);
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        float sum_abs = 0.0f;
        for (int j = 0; j < qk; j++) sum_abs += fabsf(x[i*qk + j]);
        y[i].d = OLM_FP32_TO_FP16(sum_abs / qk);
        memset(y[i].qs, 0, qk/8);
        for (int j = 0; j < qk; ++j) {
            if (x[i*qk + j] >= 0.0f)
                y[i].qs[j/8] |= (1 << (j%8));
        }
    }
}

void dequantize_row_q1_0(const olm_block_q1_0 *x, float *y, int64_t k) {
    const int qk = OLM_QK1_0;
    assert(k % qk == 0);
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        const float d = OLM_FP16_TO_FP32(x[i].d);
        for (int j = 0; j < qk; ++j) {
            y[i*qk + j] = (x[i].qs[j/8] & (1 << (j%8))) ? d : -d;
        }
    }
}

// Q2_0: 2-bit, 64 elements
void quantize_row_q2_0_ref(const float *x, olm_block_q2_0 *y, int64_t k) {
    const int qk = OLM_QK2_0;
    assert(k % qk == 0);
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        float amax = 0.0f;
        for (int j = 0; j < qk; j++) {
            const float a = fabsf(x[i*qk + j]);
            if (a > amax) amax = a;
        }
        const float d = amax;
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = OLM_FP32_TO_FP16(d);
        memset(y[i].qs, 0, qk/4);
        for (int j = 0; j < qk; ++j) {
            int q = (int)roundf(x[i*qk + j] * id) + 1;
            if (q < 0) q = 0;
            if (q > 3) q = 3;
            y[i].qs[j/4] |= (q & 3) << (2*(j%4));
        }
    }
}

void dequantize_row_q2_0(const olm_block_q2_0 *x, float *y, int64_t k) {
    const int qk = OLM_QK2_0;
    assert(k % qk == 0);
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        const float d = OLM_FP16_TO_FP32(x[i].d);
        for (int j = 0; j < qk; ++j) {
            int q = (x[i].qs[j/4] >> (2*(j%4))) & 3;
            y[i*qk + j] = d * (q - 1);
        }
    }
}

// Dot product: vec_dot helper for quantized x quantized
static float vec_dot_q4_0_q8_0(const olm_block_q4_0 *x, const olm_block_q8_0 *y, int nb) {
    float result = 0.0f;
    for (int i = 0; i < nb; i++) {
        const float d4 = OLM_FP16_TO_FP32(x[i].d);
        const float d8 = OLM_FP16_TO_FP32(y[i].d);
        int sumi = 0;
        for (int j = 0; j < OLM_QK4_0/2; ++j) {
            const int v0 = (x[i].qs[j] & 0x0F) - 8;
            const int v1 = (x[i].qs[j] >> 4) - 8;
            sumi += v0 * y[i].qs[j];
            sumi += v1 * y[i].qs[j + OLM_QK4_0/2];
        }
        result += d4 * d8 * sumi;
    }
    return result;
}

float ggml_vec_dot_q4_0_q8_0(int n, float *s, const olm_block_q4_0 *x, const olm_block_q8_0 *y) {
    (void)s;
    assert(n % OLM_QK4_0 == 0);
    return vec_dot_q4_0_q8_0(x, y, n / OLM_QK4_0);
}

static float vec_dot_q4_1_q8_1(const olm_block_q4_1 *x, const olm_block_q8_1 *y, int nb) {
    float result = 0.0f;
    for (int i = 0; i < nb; i++) {
        const float d4 = OLM_FP16_TO_FP32(x[i].d);
        const float m4 = OLM_FP16_TO_FP32(x[i].m);
        const float d8 = OLM_FP16_TO_FP32(y[i].d);
        const float s8 = OLM_FP16_TO_FP32(y[i].s);
        int sumi = 0;
        for (int j = 0; j < OLM_QK4_1/2; ++j) {
            sumi += (x[i].qs[j] & 0x0F) * y[i].qs[j];
            sumi += (x[i].qs[j] >> 4) * y[i].qs[j + OLM_QK4_1/2];
        }
        result = d4 * d8 * sumi + m4 * s8;
    }
    return result;
}

float ggml_vec_dot_q4_1_q8_1(int n, float *s, const olm_block_q4_1 *x, const olm_block_q8_1 *y) {
    (void)s;
    assert(n % OLM_QK4_1 == 0);
    return vec_dot_q4_1_q8_1(x, y, n / OLM_QK4_1);
}

void dequantize_row(enum olm_type type, const void *x, float *y, int64_t n_elems) {
    switch (type) {
        case OLM_TYPE_F32:  memcpy(y, x, n_elems * sizeof(float)); break;
        case OLM_TYPE_F16:  { const uint16_t *f16 = x; for (int64_t i = 0; i < n_elems; i++) y[i] = OLM_FP16_TO_FP32(f16[i]); } break;
        case OLM_TYPE_Q4_0: dequantize_row_q4_0(x, y, n_elems); break;
        case OLM_TYPE_Q4_1: dequantize_row_q4_1(x, y, n_elems); break;
        case OLM_TYPE_Q5_0: dequantize_row_q5_0(x, y, n_elems); break;
        case OLM_TYPE_Q5_1: dequantize_row_q5_1(x, y, n_elems); break;
        case OLM_TYPE_Q8_0: dequantize_row_q8_0(x, y, n_elems); break;
        case OLM_TYPE_Q2_K: dequantize_row_q2_K(x, y, n_elems); break;
        case OLM_TYPE_Q3_K: dequantize_row_q3_K(x, y, n_elems); break;
        case OLM_TYPE_Q4_K: dequantize_row_q4_K(x, y, n_elems); break;
        case OLM_TYPE_Q5_K: dequantize_row_q5_K(x, y, n_elems); break;
        case OLM_TYPE_Q6_K: dequantize_row_q6_K(x, y, n_elems); break;
        case OLM_TYPE_Q8_K: dequantize_row_q8_K(x, y, n_elems); break;
        default: fprintf(stderr, "dequantize_row: unsupported type %d\n", type); break;
    }
}
