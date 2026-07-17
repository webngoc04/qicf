// RISC-V Vector Extension (RVV) SGEMM with LMUL=m8 (maximum vector width)
// void matmul_rvv_m8(float *dst, const float *a, const float *b, int m, int n, int k)

.text
.align 2
.globl matmul_rvv_m8
.type  matmul_rvv_m8, @function

// Arguments: a0=dst, a1=a, a2=b, a3=m, a4=n, a5=k
matmul_rvv_m8:
    addi    sp, sp, -32
    sw      ra, 0(sp)
    sw      s0, 4(sp)
    sw      s1, 8(sp)
    sw      s2, 12(sp)
    sw      s3, 16(sp)
    sw      s4, 20(sp)
    sw      s5, 24(sp)
    sw      s6, 28(sp)

    mv      s0, a0              // s0 = dst
    mv      s1, a1              // s1 = a
    mv      s2, a2              // s2 = b
    mv      s3, a3              // s3 = m
    mv      s4, a4              // s4 = n
    mv      s5, a5              // s5 = k

    // Query VLMAX for e32,m8
    vsetvli s6, zero, e32, m8, ta, ma  // s6 = vlmax

    slli    t0, s5, 2           // t0 = k * 4 (stride for B)

    li      t1, 0               // i = 0

.Lrow_loop_m8:
    bge     t1, s3, .Ldone_m8

    // A_row = a + i * k
    mul     t2, t1, s5
    slli    t2, t2, 2
    add     t2, s1, t2

    li      t3, 0               // j = 0

.Lcol_loop_m8:
    bge     t3, s4, .Lnext_row_m8

    sub     t4, s4, t3          // remaining columns
    mv      t5, s6
    min     t5, t5, t4          // vl = min(vlmax, remaining)

    vsetvli zero, t5, e32, m8, ta, ma
    vmv.v.i v0, 0               // single accumulator (m8 uses all regs)

    li      t6, 0               // l = 0

.Lk_loop_m8:
    addi    t4, t6, 8
    bgt     t4, s5, .Lk_cleanup_m8

    // Load A[i][l+0..7]
    slli    t4, t6, 2
    add     t4, t2, t4
    flw     ft0, 0(t4)
    flw     ft1, 4(t4)
    flw     ft2, 8(t4)
    flw     ft3, 12(t4)
    flw     ft4, 16(t4)
    flw     ft5, 20(t4)
    flw     ft6, 24(t4)
    flw     ft7, 28(t4)

    // Base address for B^T[j..j+vl-1][l]
    mul     t4, t3, s5
    add     t4, t4, t6
    slli    t4, t4, 2
    add     t4, s2, t4

    vsetvli zero, t5, e32, m8, ta, ma

    // l+0
    vlse32.v v8, (t4), t0
    vfmacc.vf v0, ft0, v8
    // l+1
    addi    t4, t4, 4
    vlse32.v v8, (t4), t0
    vfmacc.vf v0, ft1, v8
    // l+2
    addi    t4, t4, 4
    vlse32.v v16, (t4), t0
    vfmacc.vf v0, ft2, v16
    // l+3
    addi    t4, t4, 4
    vlse32.v v16, (t4), t0
    vfmacc.vf v0, ft3, v16
    // l+4
    addi    t4, t4, 4
    vlse32.v v24, (t4), t0
    vfmacc.vf v0, ft4, v24
    // l+5
    addi    t4, t4, 4
    vlse32.v v24, (t4), t0
    vfmacc.vf v0, ft5, v24
    // l+6
    addi    t4, t4, 4
    vlse32.v v8, (t4), t0
    vfmacc.vf v0, ft6, v8
    // l+7
    addi    t4, t4, 4
    vlse32.v v8, (t4), t0
    vfmacc.vf v0, ft7, v8

    addi    t6, t6, 8
    j       .Lk_loop_m8

.Lk_cleanup_m8:
    bge     t6, s5, .Lk_done_m8

    slli    t4, t6, 2
    add     t4, t2, t4
    flw     ft0, 0(t4)

    mul     t4, t3, s5
    add     t4, t4, t6
    slli    t4, t4, 2
    add     t4, s2, t4

    vsetvli zero, t5, e32, m8, ta, ma
    vlse32.v v8, (t4), t0
    vfmacc.vf v0, ft0, v8

    addi    t6, t6, 1
    j       .Lk_cleanup_m8

.Lk_done_m8:
    // Store C[i][j..j+vl-1]
    mul     t4, t1, s4
    add     t4, t4, t3
    slli    t4, t4, 2
    add     t4, s0, t4

    vsetvli zero, t5, e32, m8, ta, ma
    vse32.v v0, (t4)

    add     t3, t3, t5          // j += vl
    j       .Lcol_loop_m8

.Lnext_row_m8:
    addi    t1, t1, 1
    j       .Lrow_loop_m8

.Ldone_m8:
    lw      ra, 0(sp)
    lw      s0, 4(sp)
    lw      s1, 8(sp)
    lw      s2, 12(sp)
    lw      s3, 16(sp)
    lw      s4, 20(sp)
    lw      s5, 24(sp)
    lw      s6, 28(sp)
    addi    sp, sp, 32
    ret
