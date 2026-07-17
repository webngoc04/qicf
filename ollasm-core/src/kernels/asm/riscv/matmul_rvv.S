// RISC-V Vector Extension (RVV) SGEMM: C[m][n] = A[m][k] * B^T[n][k]
// void matmul_rvv(float *dst, const float *a, const float *b, int m, int n, int k)

.text
.align 2
.globl matmul_rvv
.type  matmul_rvv, @function

// Arguments: a0=dst, a1=a, a2=b, a3=m, a4=n, a5=k
matmul_rvv:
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

    // Query VLMAX for e32
    vsetvli s6, zero, e32, m1, ta, ma  // s6 = vlmax

    li      t1, 0               // i = 0

.Lrow_loop:
    bge     t1, s3, .Ldone

    // A_row = a + i * k
    mul     t2, t1, s5
    slli    t2, t2, 2
    add     t2, s1, t2

    li      t3, 0               // j = 0

.Lcol_loop:
    bge     t3, s4, .Lnext_row

    sub     t4, s4, t3          // remaining columns
    mv      t5, s6
    min     t5, t5, t4          // vl = min(vlmax, remaining)

    vsetvli zero, t5, e32, m1, ta, ma
    vmv.v.i v0, 0               // accumulator

    li      t6, 0               // l = 0

.Lk_loop:
    bge     t6, s5, .Lk_done

    // Load A[i][l]
    add     t4, t2, t6, slli 2
    flw     ft0, 0(t4)

    // Strided load: B^T[j..j+vl-1][l]
    // Address = b + (j*k + l)*4, stride = k*4 bytes
    mul     t4, t3, s5
    add     t4, t4, t6
    slli    t4, t4, 2
    add     t4, s2, t4
    slli    t0, s5, 2           // stride = k*4

    vsetvli zero, t5, e32, m1, ta, ma
    vlse32.v v8, (t4), t0       // strided load

    vfmv.v.f v9, ft0
    vfmacc.vv v0, v8, v9        // acc += A[i][l] * B^T[...][l]

    addi    t6, t6, 1
    j       .Lk_loop

.Lk_done:
    // Store C[i][j..j+vl-1]
    mul     t4, t1, s4
    add     t4, t4, t3
    slli    t4, t4, 2
    add     t4, s0, t4

    vsetvli zero, t5, e32, m1, ta, ma
    vse32.v v0, (t4)

    add     t3, t3, t5          // j += vl
    j       .Lcol_loop

.Lnext_row:
    addi    t1, t1, 1
    j       .Lrow_loop

.Ldone:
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
