// RISC-V Vector Extension (RVV) dot product: Q4_0 * Q8_0
// float vec_dot_q4_0_q8_0_rvv(int n, const olm_block_q4_0 *x, const olm_block_q8_0 *y)
// Each Q4_0 block: [d_f16(2B) | qs_nibbles(16B)] -> 32 elements
// Each Q8_0 block: [d_f16(2B) | qs_int8(32B)] -> 32 elements

.text
.align 2
.globl vec_dot_q4_0_q8_0_rvv
.type  vec_dot_q4_0_q8_0_rvv, @function

vec_dot_q4_0_q8_0_rvv:
    // a0 = n, a1 = x, a2 = y
    li      t0, 32
    div     t1, a0, t0              // nb = n / 32
    beqz    t1, .Ldone

    fmv.w.x fa0, zero               // float result accumulator

.Lloop:
    // Load d_x (f16 at offset 0) -> f32
    flh     ft0, 0(a1)
    fcvt.s.h fa1, ft0               // d_x as f32

    // Load x qs: 16 nibble-packed bytes at offset 2
    addi    t2, a1, 2
    vsetivli zero, 16, e8, m1, ta, ma
    vle8.v  v1, (t2)                // v1 = qs_x[0..15]

    // Load d_y (f16 at offset 0) -> f32
    flh     ft1, 0(a2)
    fcvt.s.h fa2, ft1               // d_y as f32

    // Load y qs: 32 int8 at offset 2
    addi    t3, a2, 2
    vle8.v  v2, (t3)                // v2 = qs_y[0..15]
    addi    t3, a2, 18
    vle8.v  v3, (t3)                // v3 = qs_y[16..31]

    // Low nibbles: qs[i] & 0x0F
    li      t4, 0x0F
    vand.vx v4, v1, t4              // v4 = low nibbles [l0..l15]

    // High nibbles: qs[i] >> 4
    li      t5, 4
    vsrl.vx v5, v1, t5
    vand.vx v5, v5, t4              // v5 = high nibbles [h0..h15]

    // Subtract 8
    li      t6, 8
    vsub.vx v4, v4, t6              // l_i - 8
    vsub.vx v5, v5, t6              // h_i - 8

    // Process in 4 groups of 8 elements, accumulating into v0 (e32,m1)
    vsetivli zero, 8, e16, m1, ta, ma
    vsext.vf2 v8, v4
    vsext.vf2 v9, v2
    vwmul.vv v10, v8, v9
    vsetivli zero, 8, e32, m2, ta, ma
    vmv.v.v  v12, v10

    vsetivli zero, 8, e8, m1, ta, ma
    vslidedown.vi v6, v4, 8
    vslidedown.vi v7, v2, 8
    vsetivli zero, 8, e16, m1, ta, ma
    vsext.vf2 v8, v6
    vsext.vf2 v9, v7
    vwmul.vv v10, v8, v9
    vsetivli zero, 8, e32, m2, ta, ma
    vadd.vv  v12, v12, v10

    vsetivli zero, 8, e16, m1, ta, ma
    vsext.vf2 v8, v5
    vsext.vf2 v9, v3
    vwmul.vv v10, v8, v9
    vsetivli zero, 8, e32, m2, ta, ma
    vadd.vv  v12, v12, v10

    vsetivli zero, 8, e8, m1, ta, ma
    vslidedown.vi v6, v5, 8
    vslidedown.vi v7, v3, 8
    vsetivli zero, 8, e16, m1, ta, ma
    vsext.vf2 v8, v6
    vsext.vf2 v9, v7
    vwmul.vv v10, v8, v9
    vsetivli zero, 8, e32, m2, ta, ma
    vadd.vv  v12, v12, v10

    vmv.v.i  v14, 0
    vredsum.vs v14, v12, v14
    vmv.x.s  t4, v14
    fcvt.s.w fa3, t4

    // result += sumi * d_x * d_y
    fmul.s  fa4, fa1, fa2
    fmul.s  fa3, fa3, fa4
    fadd.s  fa0, fa0, fa3

    li      t0, 18
    add     a1, a1, t0
    li      t0, 34
    add     a2, a2, t0
    addi    t1, t1, -1
    bnez    t1, .Lloop

.Ldone:
    ret
