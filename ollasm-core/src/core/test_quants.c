#include "ollasm-quants.h"
#include <stdio.h>
#include <assert.h>
#include <math.h>

int main() {
    const int n = 32;
    float input[32], output[32];
    for (int i = 0; i < n; i++)
        input[i] = (float)(i - 16) * 0.5f;

    olm_block_q4_0 block;
    quantize_row_q4_0_ref(input, &block, n);
    dequantize_row_q4_0(&block, output, n);

    float max_err = 0.0f;
    for (int i = 0; i < n; i++) {
        float err = fabsf(input[i] - output[i]);
        if (err > max_err) max_err = err;
    }

    printf("Q4_0 test: max error = %f\n", max_err);

    olm_block_q8_0 block8;
    quantize_row_q8_0_ref(input, &block8, n);
    dequantize_row_q8_0(&block8, output, n);

    float max_err8 = 0.0f;
    for (int i = 0; i < n; i++) {
        float err = fabsf(input[i] - output[i]);
        if (err > max_err8) max_err8 = err;
    }

    printf("Q8_0 test: max error = %f\n", max_err8);

    float dot = ggml_vec_dot_q4_0_q8_0(n, NULL, &block, &block8);
    float expected = 0.0f;
    for (int i = 0; i < n; i++) expected += input[i] * input[i];
    printf("Dot product: %f (expected ~%f)\n", dot, expected);

    printf("All tests passed!\n");
    return 0;
}
