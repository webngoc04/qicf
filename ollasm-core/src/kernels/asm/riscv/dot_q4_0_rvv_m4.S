// RISC-V Vector Extension (RVV) Q4_0*Q8_0 dot product with LMUL=m4
// float vec_dot_q4_0_q8_0_rvv_m4(int n, const void *x, const void *y)
// Processes 4 Q4_0/Q8_0 blocks per outer iteration using wider LMUL

.text
.align 2
.globl vec_dot_q4_0_q8_0_rvv_m4
.type  vec_dot_q4_0_q8_0_rvv_m4, @function

vec_dot_q4_0_q8_0_rvv_m4:
    // a0 = n, a1 = x, a2 = y
    li      t0, 32
    div     t1, a0, t0              // nb = n / 32
    beqz    t1, .Ldone_m4

    fmv.w.x fa0, zero               // float result accumulator

    // Set LMUL=m4 for wider vector processing
    vsetvli zero, zero, e8, m4, ta, ma

.Lloop_4:
    li      t0, 4
    blt     t1, t0, .Lcleanup_m4

    // Pre-compute d_x * d_y for each of 4 blocks
    flh     ft0, 0(a1)
    fcvt.s.h fa1, ft0
    flh     ft0, 0(a2)
    fcvt.s.h fa5, ft0
    fmul.s  ft0, fa1, fa5            // d_x0 * d_y0

    flh     ft1, 18(a1)
    fcvt.s.h fa2, ft1
    flh     ft1, 34(a2)
    fcvt.s.h fa6, ft1
    fmul.s  ft1, fa2, fa6            // d_x1 * d_y1

    flh     ft2, 36(a1)
    fcvt.s.h fa3, ft2
    flh     ft2, 68(a2)
    fcvt.s.h fa7, ft2
    fmul.s  ft2, fa3, fa7            // d_x2 * d_y2

    flh     ft3, 54(a1)
    fcvt.s.h fa4, ft3
    flh     ft3, 102(a2)
    fcvt.s.h ft5, ft3
    fmul.s  ft3, fa4, ft5            // d_x3 * d_y3

    // === Block 0: x offset 2, y offset 2 ===
    addi    t2, a1, 2
    addi    t3, a2, 2
    vsetivli zero, 16, e8, m1, ta, ma
    vle8.v  v1, (t2)
    vle8.v  v2, (t3)
    addi    t3, a2, 18
    vle8.v  v3, (t3)

    li      t4, 0x0F
    vand.vx v4, v1, t4
    li      t5, 4
    vsrl.vx v5, v1, t5
    vand.vx v5, v5, t4
    li      t6, 8
    vsub.vx v4, v4, t6
    vsub.vx v5, v5, t6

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
    fcvt.s.w ft6, t4
    fmul.s  ft6, ft6, ft0
    fadd.s  fa0, fa0, ft6

    // === Block 1: x offset 20, y offset 36 ===
    addi    t2, a1, 20
    addi    t3, a2, 36
    vsetivli zero, 16, e8, m1, ta, ma
    vle8.v  v1, (t2)
    vle8.v  v2, (t3)
    addi    t3, a2, 52
    vle8.v  v3, (t3)

    li      t4, 0x0F
    vand.vx v4, v1, t4
    li      t5, 4
    vsrl.vx v5, v1, t5
    vand.vx v5, v5, t4
    li      t6, 8
    vsub.vx v4, v4, t6
    vsub.vx v5, v5, t6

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
    fcvt.s.w ft6, t4
    fmul.s  ft6, ft6, ft1
    fadd.s  fa0, fa0, ft6

    // === Block 2: x offset 38, y offset 70 ===
    addi    t2, a1, 38
    addi    t3, a2, 70
    vsetivli zero, 16, e8, m1, ta, ma
    vle8.v  v1, (t2)
    vle8.v  v2, (t3)
    addi    t3, a2, 86
    vle8.v  v3, (t3)

    li      t4, 0x0F
    vand.vx v4, v1, t4
    li      t5, 4
    vsrl.vx v5, v1, t5
    vand.vx v5, v5, t4
    li      t6, 8
    vsub.vx v4, v4, t6
    vsub.vx v5, v5, t6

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
    fcvt.s.w ft6, t4
    fmul.s  ft6, ft6, ft2
    fadd.s  fa0, fa0, ft6

    // === Block 3: x offset 56, y offset 104 ===
    addi    t2, a1, 56
    addi    t3, a2, 104
    vsetivli zero, 16, e8, m1, ta, ma
    vle8.v  v1, (t2)
    vle8.v  v2, (t3)
    addi    t3, a2, 120
    vle8.v  v3, (t3)

    li      t4, 0x0F
    vand.vx v4, v1, t4
    li      t5, 4
    vsrl.vx v5, v1, t5
    vand.vx v5, v5, t4
    li      t6, 8
    vsub.vx v4, v4, t6
    vsub.vx v5, v5, t6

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
    fcvt.s.w ft6, t4
    fmul.s  ft6, ft6, ft3
    fadd.s  fa0, fa0, ft6

    // Advance past 4 blocks
    li      t0, 72
    add     a1, a1, t0
    li      t0, 136
    add     a2, a2, t0
    addi    t1, t1, -4
    j       .Lloop_4

.Lcleanup_m4:
    // Process remaining 1-3 blocks (same as original single-block code)
    beqz    t1, .Ldone_m4

.Lcleanup_loop_m4:
    flh     ft0, 0(a1)
    fcvt.s.h fa1, ft0

    addi    t2, a1, 2
    vsetivli zero, 16, e8, m1, ta, ma
    vle8.v  v1, (t2)

    flh     ft1, 0(a2)
    fcvt.s.h fa2, ft1

    addi    t3, a2, 2
    vle8.v  v2, (t3)
    addi    t3, a2, 18
    vle8.v  v3, (t3)

    li      t4, 0x0F
    vand.vx v4, v1, t4
    li      t5, 4
    vsrl.vx v5, v1, t5
    vand.vx v5, v5, t4
    li      t6, 8
    vsub.vx v4, v4, t6
    vsub.vx v5, v5, t6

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

    fmul.s  fa4, fa1, fa2
    fmul.s  fa3, fa3, fa4
    fadd.s  fa0, fa0, fa3

    li      t0, 18
    add     a1, a1, t0
    li      t0, 34
    add     a2, a2, t0
    addi    t1, t1, -1
    bnez    t1, .Lcleanup_loop_m4

.Ldone_m4:
    ret
