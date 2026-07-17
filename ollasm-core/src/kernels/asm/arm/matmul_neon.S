// ARM NEON SGEMM: C[m][n] = A[m][k] * B^T[n][k]
// void matmul_neon(float *dst, const float *a, const float *b, int m, int n, int k)
// Processes 4 output columns at a time with 4-wide FMLA.

.text
.align 4
.globl matmul_neon
.type  matmul_neon, %function

// Arguments: x0=dst, x1=a, x2=b, x3=m, w4=n, w5=k
matmul_neon:
    stp     x19, x20, [sp, #-16]!
    stp     x21, x22, [sp, #-16]!
    stp     x23, x24, [sp, #-16]!
    stp     x25, x26, [sp, #-16]!

    mov     x19, x0              // x19 = dst
    mov     x20, x1              // x20 = a
    mov     x21, x2              // x21 = b
    mov     x22, x3              // x22 = m
    mov     w23, w4              // w23 = n
    mov     w24, w5              // w24 = k

    mov     x25, #0              // i = 0

.Lrow_loop:
    cmp     x25, x22
    bge     .Ldone

    // A_row_base = a + i * k
    mul     x10, x25, x24
    lsl     x10, x10, #2
    add     x10, x20, x10        // x10 = &A[i][0]

    mov     w26, #0              // j = 0

.Lcol_loop:
    cmp     w26, w23
    bge     .Lnext_row

    // Check if 4 columns remaining
    sub     w11, w23, w26
    cmp     w11, #4
    blt     .Lscalar_tail

    // Process 4 columns: C[i][j..j+3]
    movi    v0.4s, #0            // acc0
    movi    v1.4s, #0            // acc1
    movi    v2.4s, #0            // acc2
    movi    v3.4s, #0            // acc3

    mov     x12, #0              // l = 0

.Lk_loop_4:
    cmp     x12, x24
    bge     .Lk_done_4

    // Load A[i][l..l+3] (4 floats)
    add     x13, x10, x12, lsl #2
    ld1     {v4.4s}, [x13]

    // B^T[j][l..l+3] -> acc0
    mul     x14, x26, x24
    add     x14, x14, x12
    add     x14, x21, x14, lsl #2
    ld1     {v5.4s}, [x14]
    fmla    v0.4s, v4.4s, v5.4s

    // B^T[j+1][l..l+3] -> acc1
    add     w15, w26, #1
    mul     x14, x15, x24
    add     x14, x14, x12
    add     x14, x21, x14, lsl #2
    ld1     {v5.4s}, [x14]
    fmla    v1.4s, v4.4s, v5.4s

    // B^T[j+2][l..l+3] -> acc2
    add     w15, w26, #2
    mul     x14, x15, x24
    add     x14, x14, x12
    add     x14, x21, x14, lsl #2
    ld1     {v5.4s}, [x14]
    fmla    v2.4s, v4.4s, v5.4s

    // B^T[j+3][l..l+3] -> acc3
    add     w15, w26, #3
    mul     x14, x15, x24
    add     x14, x14, x12
    add     x14, x21, x14, lsl #2
    ld1     {v5.4s}, [x14]
    fmla    v3.4s, v4.4s, v5.4s

    add     x12, x12, #4
    b       .Lk_loop_4

.Lk_done_4:
    // Horizontal sum each accumulator
    addp    v0.4s, v0.4s, v0.4s
    addp    v0.4s, v0.4s, v0.4s

    addp    v1.4s, v1.4s, v1.4s
    addp    v1.4s, v1.4s, v1.4s

    addp    v2.4s, v2.4s, v2.4s
    addp    v2.4s, v2.4s, v2.4s

    addp    v3.4s, v3.4s, v3.4s
    addp    v3.4s, v3.4s, v3.4s

    // Store C[i][j..j+3]
    mul     x16, x25, x23
    add     w16, w16, w26
    add     x16, x19, x16, lsl #2
    st1     {v0.s}[0], [x16]
    st1     {v1.s}[0], [x16, #4]
    st1     {v2.s}[0], [x16, #8]
    st1     {v3.s}[0], [x16, #12]

    add     w26, w26, #4
    b       .Lcol_loop

.Lscalar_tail:
    // Process remaining 1-3 columns
    mul     x10, x25, x24
    lsl     x10, x10, #2
    add     x10, x20, x10

.Ltail_col:
    cmp     w26, w23
    bge     .Lnext_row

    movi    v0.4s, #0
    mov     x12, #0

.Ltail_k:
    cmp     x12, x24
    bge     .Ltail_store

    add     x13, x10, x12, lsl #2
    ld1     {v4.4s}, [x13]

    mul     x14, x26, x24
    add     x14, x14, x12
    add     x14, x21, x14, lsl #2
    ld1     {v5.4s}, [x14]
    fmla    v0.4s, v4.4s, v5.4s

    add     x12, x12, #4
    b       .Ltail_k

.Ltail_store:
    addp    v0.4s, v0.4s, v0.4s
    addp    v0.4s, v0.4s, v0.4s

    mul     x16, x25, x23
    add     w16, w16, w26
    add     x16, x19, x16, lsl #2
    st1     {v0.s}[0], [x16]

    add     w26, w26, #1
    b       .Ltail_col

.Lnext_row:
    add     x25, x25, #1
    b       .Lrow_loop

.Ldone:
    ldp     x25, x26, [sp], #16
    ldp     x23, x24, [sp], #16
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ret
