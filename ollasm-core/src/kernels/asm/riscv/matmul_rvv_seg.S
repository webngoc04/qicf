// RISC-V Vector Extension (RVV) SGEMM using segmented strided loads (vlseg)
// void matmul_rvv_seg(float *dst, const float *a, const float *b, int m, int n, int k)
// Uses vlsseg4e32.v for loading 4 B^T columns in one instruction

.text
.align 2
.globl matmul_rvv_seg
.type  matmul_rvv_seg, @function

// Arguments: a0=dst, a1=a, a2=b, a3=m, a4=n, a5=k
matmul_rvv_seg:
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

    // Query VLMAX for e32,m1
    vsetvli s6, zero, e32, m1, ta, ma  // s6 = vlmax

    slli    t0, s5, 2           // t0 = k * 4 (stride for B)

    li      t1, 0               // i = 0

.Lrow_loop_seg:
    bge     t1, s3, .Ldone_seg

    // A_row = a + i * k
    mul     t2, t1, s5
    slli    t2, t2, 2
    add     t2, s1, t2

    li      t3, 0               // j = 0

.Lcol_loop_seg:
    bge     t3, s4, .Lnext_row_seg

    sub     t4, s4, t3          // remaining columns
    mv      t5, s6
    min     t5, t5, t4          // vl = min(vlmax, remaining)

    vsetvli zero, t5, e32, m1, ta, ma
    vmv.v.i v0, 0               // acc0 for l+0
    vmv.v.i v1, 0               // acc1 for l+1
    vmv.v.i v2, 0               // acc2 for l+2
    vmv.v.i v3, 0               // acc3 for l+3

    li      t6, 0               // l = 0 (element offset into k)

.Lk_loop_seg:
    addi    t4, t6, 4
    bgt     t4, s5, .Lk_cleanup_seg

    // Load A[i][l+0..3]
    slli    t4, t6, 2
    add     t4, t2, t4
    flw     ft0, 0(t4)
    flw     ft1, 4(t4)
    flw     ft2, 8(t4)
    flw     ft3, 12(t4)

    // Base address for B^T[j..j+vl-1][l]
    mul     t4, t3, s5
    add     t4, t4, t6
    slli    t4, t4, 2
    add     t4, s2, t4

    // Segmented strided load: loads 4 B^T columns in one instruction
    // v8 = B^T[j..j+vl-1][l+0]
    // v9 = B^T[j..j+vl-1][l+1]
    // v10 = B^T[j..j+vl-1][l+2]
    // v11 = B^T[j..j+vl-1][l+3]
    vsetvli zero, t5, e32, m1, ta, ma
    vlsseg4e32.v v8, (t4), t0

    vfmacc.vf v0, ft0, v8       // v0 += A[i][l] * B^T[...][l]
    vfmacc.vf v1, ft1, v9       // v1 += A[i][l+1] * B^T[...][l+1]
    vfmacc.vf v2, ft2, v10      // v2 += A[i][l+2] * B^T[...][l+2]
    vfmacc.vf v3, ft3, v11      // v3 += A[i][l+3] * B^T[...][l+3]

    addi    t6, t6, 4
    j       .Lk_loop_seg

.Lk_cleanup_seg:
    bge     t6, s5, .Lk_done_seg

    // Single k element processing
    slli    t4, t6, 2
    add     t4, t2, t4
    flw     ft0, 0(t4)

    mul     t4, t3, s5
    add     t4, t4, t6
    slli    t4, t4, 2
    add     t4, s2, t4

    vsetvli zero, t5, e32, m1, ta, ma
    vlse32.v v8, (t4), t0
    vfmacc.vf v0, ft0, v8

    addi    t6, t6, 1
    j       .Lk_cleanup_seg

.Lk_done_seg:
    // Sum accumulators: v0 + v1 + v2 + v3 -> v0
    vadd.vv v0, v0, v1
    vadd.vv v2, v2, v3
    vadd.vv v0, v0, v2

    // Store C[i][j..j+vl-1]
    mul     t4, t1, s4
    add     t4, t4, t3
    slli    t4, t4, 2
    add     t4, s0, t4

    vsetvli zero, t5, e32, m1, ta, ma
    vse32.v v0, (t4)

    add     t3, t3, t5          // j += vl
    j       .Lcol_loop_seg

.Lnext_row_seg:
    addi    t1, t1, 1
    j       .Lrow_loop_seg

.Ldone_seg:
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
