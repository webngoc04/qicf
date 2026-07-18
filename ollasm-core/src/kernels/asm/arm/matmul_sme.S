// ARM SME-streaming SVE SGEMM: C[m][n] = A[m][k] * B^T[n][k]
// void matmul_sme(float *dst, const float *a, const float *b, int m, int n, int k)
// Runs in SME streaming mode but uses SVE fmla on Z registers (no fmopa/ZA tile ops)

.text
.align 4
.globl matmul_sme
.type  matmul_sme, %function

// Arguments: x0=dst, x1=a, x2=b, x3=m, w4=n, w5=k
matmul_sme:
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

    smstart sm

    mov     x25, #0

    ptrue   p0.s

.Lrow_loop_sme:
    cmp     x25, x22
    bge     .Ldone_sme

    mul     x10, x25, x24
    lsl     x10, x10, #2
    add     x10, x20, x10

    mov     w26, #0

.Lcol_loop_sme:
    cmp     w26, w23
    bge     .Lnext_row_sme

    sub     w11, w23, w26
    whilelo p1.s, wzr, w11

    // Zero accumulated result vectors
    mov     z0.s, #0
    mov     z1.s, #0
    mov     z2.s, #0
    mov     z3.s, #0

    mov     x12, #0

.Lk_loop_sme:
    cmp     x12, x24
    bge     .Lk_done_sme

    ld1rw   z16.s, p0/z, [x10, x12, lsl #2]

    mul     x14, x26, x24
    add     x14, x14, x12
    lsl     x14, x14, #2
    add     x14, x21, x14

    ld1w    z17.s, p1/z, [x14, x24, lsl #2]
    fmla    z0.s, p0/m, z16.s, z17.s

    add     x14, x14, #4
    ld1w    z17.s, p1/z, [x14, x24, lsl #2]
    fmla    z1.s, p0/m, z16.s, z17.s

    add     x14, x14, #4
    ld1w    z17.s, p1/z, [x14, x24, lsl #2]
    fmla    z2.s, p0/m, z16.s, z17.s

    add     x14, x14, #4
    ld1w    z17.s, p1/z, [x14, x24, lsl #2]
    fmla    z3.s, p0/m, z16.s, z17.s

    add     x12, x12, #1
    b       .Lk_loop_sme

.Lk_done_sme:
    fadd    z0.s, z0.s, z1.s
    fadd    z2.s, z2.s, z3.s
    fadd    z0.s, z0.s, z2.s

    mul     x16, x25, x23
    add     w16, w16, w26
    lsl     x16, x16, #2
    add     x16, x19, x16

    st1w    z0.s, p1, [x16]

    incw    w26
    b       .Lcol_loop_sme

.Lnext_row_sme:
    add     x25, x25, #1
    b       .Lrow_loop_sme

.Ldone_sme:
    smstop sm

    ldp     x27, x28, [sp], #16
    ldp     x25, x26, [sp], #16
    ldp     x23, x24, [sp], #16
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ret
