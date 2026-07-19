#ifndef OLLASM_QUANTS_H
#define OLLASM_QUANTS_H

#include "ollasm-types.h"

#ifdef __cplusplus
extern "C" {
#endif

// Quantization (float -> quantized)
void quantize_row_q1_0_ref(const float *x, olm_block_q1_0 *y, int64_t k);
void quantize_row_q2_0_ref(const float *x, olm_block_q2_0 *y, int64_t k);
void quantize_row_q4_0_ref(const float *x, olm_block_q4_0 *y, int64_t k);
void quantize_row_q4_1_ref(const float *x, olm_block_q4_1 *y, int64_t k);
void quantize_row_q5_0_ref(const float *x, olm_block_q5_0 *y, int64_t k);
void quantize_row_q5_1_ref(const float *x, olm_block_q5_1 *y, int64_t k);
void quantize_row_q8_0_ref(const float *x, olm_block_q8_0 *y, int64_t k);
void quantize_row_q8_1_ref(const float *x, olm_block_q8_1 *y, int64_t k);
void quantize_row_q2_K_ref(const float *x, olm_block_q2_K *y, int64_t k);
void quantize_row_q3_K_ref(const float *x, olm_block_q3_K *y, int64_t k);
void quantize_row_q4_K_ref(const float *x, olm_block_q4_K *y, int64_t k);
void quantize_row_q5_K_ref(const float *x, olm_block_q5_K *y, int64_t k);
void quantize_row_q6_K_ref(const float *x, olm_block_q6_K *y, int64_t k);
void quantize_row_q8_K_ref(const float *x, olm_block_q8_K *y, int64_t k);
void quantize_row_tq1_0_ref(const float *x, olm_block_tq1_0 *y, int64_t k);
void quantize_row_tq2_0_ref(const float *x, olm_block_tq2_0 *y, int64_t k);
void quantize_row_iq3_xxs_ref(const float *x, olm_block_iq3_xxs *y, int64_t k);
void quantize_row_iq4_nl_ref(const float *x, olm_block_iq4_nl *y, int64_t k);
void quantize_row_iq4_xs_ref(const float *x, olm_block_iq4_xs *y, int64_t k);
void quantize_row_iq3_s_ref(const float *x, olm_block_iq3_s *y, int64_t k);
void quantize_row_iq2_s_ref(const float *x, olm_block_iq2_s *y, int64_t k);

// Dequantization (quantized -> float)
void dequantize_row_q1_0(const olm_block_q1_0 *x, float *y, int64_t k);
void dequantize_row_q2_0(const olm_block_q2_0 *x, float *y, int64_t k);
void dequantize_row_q4_0(const olm_block_q4_0 *x, float *y, int64_t k);
void dequantize_row_q4_1(const olm_block_q4_1 *x, float *y, int64_t k);
void dequantize_row_q5_0(const olm_block_q5_0 *x, float *y, int64_t k);
void dequantize_row_q5_1(const olm_block_q5_1 *x, float *y, int64_t k);
void dequantize_row_q8_0(const olm_block_q8_0 *x, float *y, int64_t k);
void dequantize_row_q2_K(const olm_block_q2_K *x, float *y, int64_t k);
void dequantize_row_q3_K(const olm_block_q3_K *x, float *y, int64_t k);
void dequantize_row_q4_K(const olm_block_q4_K *x, float *y, int64_t k);
void dequantize_row_q5_K(const olm_block_q5_K *x, float *y, int64_t k);
void dequantize_row_q6_K(const olm_block_q6_K *x, float *y, int64_t k);
void dequantize_row_q8_K(const olm_block_q8_K *x, float *y, int64_t k);
void dequantize_row_tq1_0(const olm_block_tq1_0 *x, float *y, int64_t k);
void dequantize_row_tq2_0(const olm_block_tq2_0 *x, float *y, int64_t k);
void dequantize_row_iq2_xxs(const olm_block_iq2_xxs *x, float *y, int64_t k);
void dequantize_row_iq2_xs(const olm_block_iq2_xs *x, float *y, int64_t k);
void dequantize_row_iq2_s(const olm_block_iq2_s *x, float *y, int64_t k);
void dequantize_row_iq3_xxs(const olm_block_iq3_xxs *x, float *y, int64_t k);
void dequantize_row_iq1_s(const olm_block_iq1_s *x, float *y, int64_t k);
void dequantize_row_iq1_m(const olm_block_iq1_m *x, float *y, int64_t k);
void dequantize_row_iq4_nl(const olm_block_iq4_nl *x, float *y, int64_t k);
void dequantize_row_iq4_xs(const olm_block_iq4_xs *x, float *y, int64_t k);
void dequantize_row_iq3_s(const olm_block_iq3_s *x, float *y, int64_t k);

// Generic dispatcher: dequantize any supported type to float
// n_elems = total number of float elements to produce (product of dimensions)
void dequantize_row(enum olm_type type, const void *x, float *y, int64_t n_elems);

// Dot product: quantized * quantized -> float (for matrix multiplication)
float ggml_vec_dot_q4_0_q8_0(int n, float *s, const olm_block_q4_0 *x, const olm_block_q8_0 *y);
float ggml_vec_dot_q4_1_q8_1(int n, float *s, const olm_block_q4_1 *x, const olm_block_q8_1 *y);
float ggml_vec_dot_q5_0_q8_0(int n, float *s, const olm_block_q5_0 *x, const olm_block_q8_0 *y);
float ggml_vec_dot_q5_1_q8_1(int n, float *s, const olm_block_q5_1 *x, const olm_block_q8_1 *y);
float ggml_vec_dot_q8_0_q8_0(int n, float *s, const olm_block_q8_0 *x, const olm_block_q8_0 *y);
float ggml_vec_dot_q2_K_q8_K(int n, float *s, const olm_block_q2_K *x, const olm_block_q8_K *y);
float ggml_vec_dot_q3_K_q8_K(int n, float *s, const olm_block_q3_K *x, const olm_block_q8_K *y);
float ggml_vec_dot_q4_K_q8_K(int n, float *s, const olm_block_q4_K *x, const olm_block_q8_K *y);
float ggml_vec_dot_q5_K_q8_K(int n, float *s, const olm_block_q5_K *x, const olm_block_q8_K *y);
float ggml_vec_dot_q6_K_q8_K(int n, float *s, const olm_block_q6_K *x, const olm_block_q8_K *y);

#ifdef __cplusplus
}
#endif

#endif
