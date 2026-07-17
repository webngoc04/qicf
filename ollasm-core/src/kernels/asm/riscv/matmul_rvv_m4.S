// RISC-V Vector Extension (RVV) SGEMM with LMUL=m4
// void matmul_rvv_m4(float *dst, const float *a, const float *b, int m, int n, int k)

.text
.align 2
.globl matmul_rvv_m4
.type  matmul_rvv_m4, @function

// Arguments: a0=dst, a1=a, a2=b, a3=m, a4=n, a5=k
matmul_rvv_m4:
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

    // Query VLMAX for e32,m4
    vsetvli s6, zero, e32, m4, ta, ma  // s6 = vlmax

    slli    t0, s5, 2           // t0 = k * 4 (stride for B)

    li      t1, 0               // i = 0

.Lrow_loop_m4:
    bge     t1, s3, .Ldone_m4

    // A_row = a + i * k
    mul     t2, t1, s5
    slli    t2, t2, 2
    add     t2, s1, t2

    li      t3, 0               // j = 0

.Lcol_loop_m4:
    bge     t3, s4, .Lnext_row_m4

    sub     t4, s4, t3          // remaining columns
    mv      t5, s6
    min     t5, t5, t4          // vl = min(vlmax, remaining)

    vsetvli zero, t5, e32, m4, ta, ma
    vmv.v.i v0, 0               // acc0 for l+0
    vmv.v.i v4, 0               // acc1 for l+1
    vmv.v.i v8, 0               // acc2 for l+2
    vmv.v.i v12, 0              // acc3 for l+3

    li      t6, 0               // l = 0 (element offset into k)

.Lk_loop_m4:
    addi    t4, t6, 4
    bgt     t4, s5, .Lk_cleanup_m4  // less than 4 remaining

    // Load A[i][l+0..3]
    slli    t4, t6, 2
    add     t4, t2, t4
    flw     ft0, 0(t4)
    flw     ft1, 4(t4)
    flw     ft2, 8(t4)
    flw     ft3, 12(t4)

    // Load B^T[j..j+vl-1][l+0..3] with strided loads
    mul     t4, t3, s5
    add     t4, t4, t6
    slli    t4, t4, 2
    add     t4, s2, t4

    vsetvli zero, t5, e32, m4, ta, ma
    vlse32.v v16, (t4), t0          // v16 = B^T[j..j+vl-1][l+0]
    vfmacc.vf v0, ft0, v16          // v0 += A[i][l] * B^T[...][l]

    addi    t4, t4, 4
    vlse32.v v20, (t4), t0          // v20 = B^T[j..j+vl-1][l+1]
    vfmacc.vf v4, ft1, v20          // v4 += A[i][l+1] * B^T[...][l+1]

    addi    t4, t4, 4
    vlse32.v v24, (t4), t0          // v24 = B^T[j..j+vl-1][l+2]
    vfmacc.vf v8, ft2, v24          // v8 += A[i][l+2] * B^T[...][l+2]

    addi    t4, t4, 4
    vlse32.v v28, (t4), t0          // v28 = B^T[j..j+vl-1][l+3]
    vfmacc.vf v12, ft3, v28         // v12 += A[i][l+3] * B^T[...][l+3]

    addi    t6, t6, 4
    j       .Lk_loop_m4

.Lk_cleanup_m4:
    bge     t6, s5, .Lk_done_m4

    // Single k element processing (same as original, into v0)
    slli    t4, t6, 2
    add     t4, t2, t4
    flw     ft0, 0(t4)

    mul     t4, t3, s5
    add     t4, t4, t6
    slli    t4, t4, 2
    add     t4, s2, t4

    vsetvli zero, t5, e32, m4, ta, ma
    vlse32.v v16, (t4), t0
    vfmacc.vf v0, ft0, v16

    addi    t6, t6, 1
    j       .Lk_cleanup_m4

.Lk_done_m4:
    // Sum accumulators: v0 + v4 + v8 + v12 -> v0
    vadd.vv v0, v0, v4
    vadd.vv v8, v8, v12
    vadd.vv v0, v0, v8

    // Store C[i][j..j+vl-1]
    mul     t4, t1, s4
    add     t4, t4, t3
    slli    t4, t4, 2
    add     t4, s0, t4

    vsetvli zero, t5, e32, m4, ta, ma
    vse32.v v0, (t4)

    add     t3, t3, t5          // j += vl
    j       .Lcol_loop_m4

.Lnext_row_m4:
    addi    t1, t1, 1
    j       .Lrow_loop_m4

.Ldone_m4:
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
