// RISC-V Vector Extension (RVV) Q8_0 quantized matrix multiply: C[m][n] = A[m][k] * B^T[n][k]
// void matmul_q8_0_rvv(float *dst, const olm_block_q8_0 *a, const olm_block_q8_0 *b, int m, int n, int k)
// A and B are Q8_0 quantized: each block is 34 bytes (2B d_f16 + 32B qs_int8)
// Computes dot product of corresponding A and B row blocks using RVV widening multiply

.text
.align 2
.globl matmul_q8_0_rvv
.type  matmul_q8_0_rvv, @function

// Arguments: a0=dst, a1=a, a2=b, a3=m, a4=n, a5=k
matmul_q8_0_rvv:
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

    // Compute k_blocks = k / 32
    li      t0, 32
    div     s6, s5, t0          // s6 = k_blocks

    li      t0, 34
    mul     s7, s6, t0          // s7 = k_blocks * 34 (row stride in bytes)

    li      t1, 0               // i = 0

.Lrow_loop_q8:
    bge     t1, s3, .Ldone_q8m

    // A_row_base = a + i * k_blocks * 34
    mul     t2, t1, s7
    add     t2, s1, t2          // t2 = &A[i][0]

    li      t3, 0               // j = 0

.Lcol_loop_q8:
    bge     t3, s4, .Lnext_row_q8m

    // B_row_base = b + j * k_blocks * 34
    mul     t4, t3, s7
    add     t4, s2, t4          // t4 = &B[j][0]

    fmv.w.x ft0, zero           // acc = 0.0f

    li      t5, 0               // block_idx = 0

.Lk_loop_q8m:
    bge     t5, s6, .Lk_done_q8m

    // A_block = A_row_base + block_idx * 34
    li      t0, 34
    mul     t6, t5, t0
    add     t0, t2, t6          // t0 = &A[i][block_idx]

    // B_block = B_row_base + block_idx * 34
    add     t6, t4, t6          // t6 = &B[j][block_idx]

    // Load d_x and d_y
    flh     ft1, 0(t0)
    fcvt.s.h ft1, ft1
    flh     ft2, 0(t6)
    fcvt.s.h ft2, ft2
    fmul.s  ft3, ft1, ft2       // d_prod = d_x * d_y

    // Load qs_x and qs_y
    addi    t0, t0, 2
    addi    t6, t6, 2

    li      a6, 32
    vsetvli zero, a6, e8, m2, ta, ma
    vle8.v  v0, (t0)            // v0 = qs_x[0..31]
    vle8.v  v1, (t6)            // v1 = qs_y[0..31]

    // Widen multiply and sum
    vsetvli zero, a6, e16, m4, ta, ma
    vwmul.vv v2, v0, v1         // v2 = qs_x * qs_y (e16)
    vwredusum.vs v4, v2, v2     // sum to int32 scalar

    vsetvli zero, zero, e32, m1, ta, ma
    vmv.x.s a6, v4
    fcvt.s.w ft4, a6            // sum as float

    fmul.s  ft4, ft4, ft3
    fadd.s  ft0, ft0, ft4

    addi    t5, t5, 1
    j       .Lk_loop_q8m

.Lk_done_q8m:
    // Store C[i][j] = acc
    mul     t4, t1, s4
    add     t4, t4, t3
    slli    t4, t4, 2
    add     t4, s0, t4
    fsw     ft0, 0(t4)

    addi    t3, t3, 1
    j       .Lcol_loop_q8

.Lnext_row_q8m:
    addi    t1, t1, 1
    j       .Lrow_loop_q8

.Ldone_q8m:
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
