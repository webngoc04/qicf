// RISC-V Vector Extension (RVV) Q4_0*Q8_0 dot product with LMUL=m8 (maximum)
// float vec_dot_q4_0_q8_0_rvv_m8(int n, const void *x, const void *y)
// Processes 8 Q4_0/Q8_0 blocks per outer iteration

.text
.align 2
.globl vec_dot_q4_0_q8_0_rvv_m8
.type  vec_dot_q4_0_q8_0_rvv_m8, @function

vec_dot_q4_0_q8_0_rvv_m8:
    // a0 = n, a1 = x, a2 = y
    li      t0, 32
    div     t1, a0, t0              // nb = n / 32
    beqz    t1, .Ldone_m8

    fmv.w.x fa0, zero               // float result accumulator

    // Set LMUL=m8 for maximum vector width
    vsetvli zero, zero, e8, m8, ta, ma

.Lloop_8:
    li      t0, 8
    blt     t1, t0, .Lcleanup_m8

    // Pre-compute d_x * d_y for each of 8 blocks
    // Store scale factors on stack to free float regs
    addi    sp, sp, -32
    flh     ft0, 0(a1)
    fcvt.s.h ft1, ft0
    flh     ft0, 0(a2)
    fcvt.s.h ft2, ft0
    fmul.s  ft0, ft1, ft2
    fsw     ft0, 0(sp)              // d_x0 * d_y0

    flh     ft0, 18(a1)
    fcvt.s.h ft1, ft0
    flh     ft0, 34(a2)
    fcvt.s.h ft2, ft0
    fmul.s  ft0, ft1, ft2
    fsw     ft0, 4(sp)              // d_x1 * d_y1

    flh     ft0, 36(a1)
    fcvt.s.h ft1, ft0
    flh     ft0, 68(a2)
    fcvt.s.h ft2, ft0
    fmul.s  ft0, ft1, ft2
    fsw     ft0, 8(sp)              // d_x2 * d_y2

    flh     ft0, 54(a1)
    fcvt.s.h ft1, ft0
    flh     ft0, 102(a2)
    fcvt.s.h ft2, ft0
    fmul.s  ft0, ft1, ft2
    fsw     ft0, 12(sp)             // d_x3 * d_y3

    flh     ft0, 72(a1)
    fcvt.s.h ft1, ft0
    flh     ft0, 136(a2)
    fcvt.s.h ft2, ft0
    fmul.s  ft0, ft1, ft2
    fsw     ft0, 16(sp)             // d_x4 * d_y4

    flh     ft0, 90(a1)
    fcvt.s.h ft1, ft0
    flh     ft0, 170(a2)
    fcvt.s.h ft2, ft0
    fmul.s  ft0, ft1, ft2
    fsw     ft0, 20(sp)             // d_x5 * d_y5

    flh     ft0, 108(a1)
    fcvt.s.h ft1, ft0
    flh     ft0, 204(a2)
    fcvt.s.h ft2, ft0
    fmul.s  ft0, ft1, ft2
    fsw     ft0, 24(sp)             // d_x6 * d_y6

    flh     ft0, 126(a1)
    fcvt.s.h ft1, ft0
    flh     ft0, 238(a2)
    fcvt.s.h ft2, ft0
    fmul.s  ft0, ft1, ft2
    fsw     ft0, 28(sp)             // d_x7 * d_y7

    // Process 8 blocks, each with m1 computation
    // Block 0: x offset 2, y offset 2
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
    flw     ft7, 0(sp)
    fmul.s  ft6, ft6, ft7
    fadd.s  fa0, fa0, ft6

    // Block 1: x offset 20, y offset 36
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
    flw     ft7, 4(sp)
    fmul.s  ft6, ft6, ft7
    fadd.s  fa0, fa0, ft6

    // Block 2: x offset 38, y offset 70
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
    flw     ft7, 8(sp)
    fmul.s  ft6, ft6, ft7
    fadd.s  fa0, fa0, ft6

    // Block 3: x offset 56, y offset 104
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
    flw     ft7, 12(sp)
    fmul.s  ft6, ft6, ft7
    fadd.s  fa0, fa0, ft6

    // Block 4: x offset 74, y offset 138
    addi    t2, a1, 74
    addi    t3, a2, 138
    vsetivli zero, 16, e8, m1, ta, ma
    vle8.v  v1, (t2)
    vle8.v  v2, (t3)
    addi    t3, a2, 154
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
    flw     ft7, 16(sp)
    fmul.s  ft6, ft6, ft7
    fadd.s  fa0, fa0, ft6

    // Block 5: x offset 92, y offset 172
    addi    t2, a1, 92
    addi    t3, a2, 172
    vsetivli zero, 16, e8, m1, ta, ma
    vle8.v  v1, (t2)
    vle8.v  v2, (t3)
    addi    t3, a2, 188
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
    flw     ft7, 20(sp)
    fmul.s  ft6, ft6, ft7
    fadd.s  fa0, fa0, ft6

    // Block 6: x offset 110, y offset 206
    addi    t2, a1, 110
    addi    t3, a2, 206
    vsetivli zero, 16, e8, m1, ta, ma
    vle8.v  v1, (t2)
    vle8.v  v2, (t3)
    addi    t3, a2, 222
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
    flw     ft7, 24(sp)
    fmul.s  ft6, ft6, ft7
    fadd.s  fa0, fa0, ft6

    // Block 7: x offset 128, y offset 240
    addi    t2, a1, 128
    addi    t3, a2, 240
    vsetivli zero, 16, e8, m1, ta, ma
    vle8.v  v1, (t2)
    vle8.v  v2, (t3)
    addi    t3, a2, 256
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
    flw     ft7, 28(sp)
    fmul.s  ft6, ft6, ft7
    fadd.s  fa0, fa0, ft6

    addi    sp, sp, 32
    li      t0, 144
    add     a1, a1, t0              // 8 * 18
    li      t0, 272
    add     a2, a2, t0              // 8 * 34
    addi    t1, t1, -8
    j       .Lloop_8

.Lcleanup_m8:
    beqz    t1, .Ldone_m8

.Lcleanup_loop_m8:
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
    bnez    t1, .Lcleanup_loop_m8

.Ldone_m8:
    ret
