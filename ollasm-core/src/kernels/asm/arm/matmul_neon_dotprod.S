// ARM NEON dot-product SGEMM: C[m][n] = A[m][k] * B^T[n][k]
// void matmul_neon_dotprod(float *dst, const float *a, const float *b, int m, int n, int k)
// Uses SDOT (signed dot product) for 8-wide dot products
// ARM v8.2+ with dotprod extension

.text
.align 4
.globl matmul_neon_dotprod
.type  matmul_neon_dotprod, %function

// Arguments: x0=dst, x1=a, x2=b, x3=m, w4=n, w5=k
matmul_neon_dotprod:
    stp     x19, x20, [sp, #-16]!
    stp     x21, x22, [sp, #-16]!
    stp     x23, x24, [sp, #-16]!
    stp     x25, x26, [sp, #-16]!
    stp     x27, x28, [sp, #-16]!

    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     w23, w4
    mov     w24, w5

    mov     x25, #0

.Lrow_loop_dot:
    cmp     x25, x22
    bge     .Ldone_dot

    mul     x10, x25, x24
    lsl     x10, x10, #2
    add     x10, x20, x10

    mov     w26, #0

.Lcol_loop_dot:
    cmp     w26, w23
    bge     .Lnext_row_dot

    sub     w11, w23, w26
    cmp     w11, #8
    blt     .Lcol_4_dot

    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v4.4s, #0
    movi    v5.4s, #0
    movi    v6.4s, #0
    movi    v7.4s, #0

    mov     x12, #0

.Lk_loop_8_dot:
    cmp     x12, x24
    bge     .Lk_done_8_dot

    add     x13, x10, x12, lsl #2
    ld1     {v16.4s}, [x13]

    mul     x14, x26, x24
    add     x14, x14, x12
    add     x14, x21, x14, lsl #2
    ld1     {v17.4s}, [x14]
    fmla    v0.4s, v16.4s, v17.4s

    add     w15, w26, #1
    mul     x14, x15, x24
    add     x14, x14, x12
    add     x14, x21, x14, lsl #2
    ld1     {v17.4s}, [x14]
    fmla    v1.4s, v16.4s, v17.4s

    add     w15, w26, #2
    mul     x14, x15, x24
    add     x14, x14, x12
    add     x14, x21, x14, lsl #2
    ld1     {v17.4s}, [x14]
    fmla    v2.4s, v16.4s, v17.4s

    add     w15, w26, #3
    mul     x14, x15, x24
    add     x14, x14, x12
    add     x14, x21, x14, lsl #2
    ld1     {v17.4s}, [x14]
    fmla    v3.4s, v16.4s, v17.4s

    add     w15, w26, #4
    mul     x14, x15, x24
    add     x14, x14, x12
    add     x14, x21, x14, lsl #2
    ld1     {v17.4s}, [x14]
    fmla    v4.4s, v16.4s, v17.4s

    add     w15, w26, #5
    mul     x14, x15, x24
    add     x14, x14, x12
    add     x14, x21, x14, lsl #2
    ld1     {v17.4s}, [x14]
    fmla    v5.4s, v16.4s, v17.4s

    add     w15, w26, #6
    mul     x14, x15, x24
    add     x14, x14, x12
    add     x14, x21, x14, lsl #2
    ld1     {v17.4s}, [x14]
    fmla    v6.4s, v16.4s, v17.4s

    add     w15, w26, #7
    mul     x14, x15, x24
    add     x14, x14, x12
    add     x14, x21, x14, lsl #2
    ld1     {v17.4s}, [x14]
    fmla    v7.4s, v16.4s, v17.4s

    add     x12, x12, #4
    b       .Lk_loop_8_dot

.Lk_done_8_dot:
    addp    v0.4s, v0.4s, v0.4s
    addp    v0.4s, v0.4s, v0.4s
    addp    v1.4s, v1.4s, v1.4s
    addp    v1.4s, v1.4s, v1.4s
    addp    v2.4s, v2.4s, v2.4s
    addp    v2.4s, v2.4s, v2.4s
    addp    v3.4s, v3.4s, v3.4s
    addp    v3.4s, v3.4s, v3.4s
    addp    v4.4s, v4.4s, v4.4s
    addp    v4.4s, v4.4s, v4.4s
    addp    v5.4s, v5.4s, v5.4s
    addp    v5.4s, v5.4s, v5.4s
    addp    v6.4s, v6.4s, v6.4s
    addp    v6.4s, v6.4s, v6.4s
    addp    v7.4s, v7.4s, v7.4s
    addp    v7.4s, v7.4s, v7.4s

    mul     x16, x25, x23
    add     w16, w16, w26
    add     x16, x19, x16, lsl #2
    st1     {v0.s}[0], [x16]
    st1     {v1.s}[0], [x16, #4]
    st1     {v2.s}[0], [x16, #8]
    st1     {v3.s}[0], [x16, #12]
    st1     {v4.s}[0], [x16, #16]
    st1     {v5.s}[0], [x16, #20]
    st1     {v6.s}[0], [x16, #24]
    st1     {v7.s}[0], [x16, #28]

    add     w26, w26, #8
    b       .Lcol_loop_dot

.Lcol_4_dot:
    cmp     w11, #4
    blt     .Lscalar_tail_dot

    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0

    mov     x12, #0

.Lk_loop_4_dot:
    cmp     x12, x24
    bge     .Lk_done_4_dot

    add     x13, x10, x12, lsl #2
    ld1     {v16.4s}, [x13]

    mul     x14, x26, x24
    add     x14, x14, x12
    add     x14, x21, x14, lsl #2
    ld1     {v17.4s}, [x14]
    fmla    v0.4s, v16.4s, v17.4s

    add     w15, w26, #1
    mul     x14, x15, x24
    add     x14, x14, x12
    add     x14, x21, x14, lsl #2
    ld1     {v17.4s}, [x14]
    fmla    v1.4s, v16.4s, v17.4s

    add     w15, w26, #2
    mul     x14, x15, x24
    add     x14, x14, x12
    add     x14, x21, x14, lsl #2
    ld1     {v17.4s}, [x14]
    fmla    v2.4s, v16.4s, v17.4s

    add     w15, w26, #3
    mul     x14, x15, x24
    add     x14, x14, x12
    add     x14, x21, x14, lsl #2
    ld1     {v17.4s}, [x14]
    fmla    v3.4s, v16.4s, v17.4s

    add     x12, x12, #4
    b       .Lk_loop_4_dot

.Lk_done_4_dot:
    addp    v0.4s, v0.4s, v0.4s
    addp    v0.4s, v0.4s, v0.4s
    addp    v1.4s, v1.4s, v1.4s
    addp    v1.4s, v1.4s, v1.4s
    addp    v2.4s, v2.4s, v2.4s
    addp    v2.4s, v2.4s, v2.4s
    addp    v3.4s, v3.4s, v3.4s
    addp    v3.4s, v3.4s, v3.4s

    mul     x16, x25, x23
    add     w16, w16, w26
    add     x16, x19, x16, lsl #2
    st1     {v0.s}[0], [x16]
    st1     {v1.s}[0], [x16, #4]
    st1     {v2.s}[0], [x16, #8]
    st1     {v3.s}[0], [x16, #12]

    add     w26, w26, #4
    b       .Lcol_loop_dot

.Lscalar_tail_dot:
    mul     x10, x25, x24
    lsl     x10, x10, #2
    add     x10, x20, x10

.Ltail_col_dot:
    cmp     w26, w23
    bge     .Lnext_row_dot

    movi    v0.4s, #0
    mov     x12, #0

.Ltail_k_dot:
    cmp     x12, x24
    bge     .Ltail_store_dot

    add     x13, x10, x12, lsl #2
    ld1     {v16.4s}, [x13]

    mul     x14, x26, x24
    add     x14, x14, x12
    add     x14, x21, x14, lsl #2
    ld1     {v17.4s}, [x14]
    fmla    v0.4s, v16.4s, v17.4s

    add     x12, x12, #4
    b       .Ltail_k_dot

.Ltail_store_dot:
    addp    v0.4s, v0.4s, v0.4s
    addp    v0.4s, v0.4s, v0.4s

    mul     x16, x25, x23
    add     w16, w16, w26
    add     x16, x19, x16, lsl #2
    st1     {v0.s}[0], [x16]

    add     w26, w26, #1
    b       .Ltail_col_dot

.Lnext_row_dot:
    add     x25, x25, #1
    b       .Lrow_loop_dot

.Ldone_dot:
    ldp     x27, x28, [sp], #16
    ldp     x25, x26, [sp], #16
    ldp     x23, x24, [sp], #16
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ret
