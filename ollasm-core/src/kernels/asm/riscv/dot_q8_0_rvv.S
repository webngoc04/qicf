// RISC-V Vector Extension (RVV) dot product: Q8_0 * Q8_0
// float vec_dot_q8_0_q8_0_rvv(int n, const olm_block_q8_0 *x, const olm_block_q8_0 *y)
// Each Q8_0 block: [d_f16(2B) | qs_int8(32B)] -> 32 elements
// Uses vwmul.vv + vwredusum.vs for efficient widening multiply and reduction

.text
.align 2
.globl vec_dot_q8_0_q8_0_rvv
.type  vec_dot_q8_0_q8_0_rvv, @function

vec_dot_q8_0_q8_0_rvv:
    // a0 = n, a1 = x, a2 = y
    li      t0, 32
    div     t1, a0, t0              // nb = n / 32
    beqz    t1, .Ldone_q8

    fmv.w.x fa0, zero               // float result accumulator

.Lloop_q8:
    // Load d_x (f16 at offset 0) -> f32
    flh     ft0, 0(a1)
    fcvt.s.h fa1, ft0               // d_x as f32

    // Load d_y (f16 at offset 0) -> f32
    flh     ft1, 0(a2)
    fcvt.s.h fa2, ft1               // d_y as f32

    // d_prod = d_x * d_y
    fmul.s  fa4, fa1, fa2

    // Load qs_x: 32 int8 at offset 2
    addi    t2, a1, 2
    // Load qs_y: 32 int8 at offset 2
    addi    t3, a2, 2

    // Load all 32 int8 elements
    li      t0, 32
    vsetvli zero, t0, e8, m2, ta, ma
    vle8.v  v0, (t2)                // v0 = qs_x[0..31] (32 x int8)
    vle8.v  v1, (t3)                // v1 = qs_y[0..31] (32 x int8)

    // Widen multiply: int8 * int8 -> int16
    vsetvli zero, t0, e16, m4, ta, ma
    vwmul.vv v2, v0, v1             // v2 = qs_x * qs_y (32 x int16)

    // Widen reduction sum to int32 scalar
    vwredusum.vs v4, v2, v2         // v4[0] = sum(v2) as int32

    // Extract scalar sum
    vsetvli zero, zero, e32, m1, ta, ma
    vmv.x.s t4, v4                  // t4 = sum as int32
    fcvt.s.w ft5, t4                // ft5 = (float)sum

    // result += sum * d_x * d_y
    fmul.s  ft5, ft5, fa4
    fadd.s  fa0, fa0, ft5

    li      t0, 34
    add     a1, a1, t0
    add     a2, a2, t0
    addi    t1, t1, -1
    bnez    t1, .Lloop_q8

.Ldone_q8:
    ret
