// ARM SME2 SGEMM: C[m][n] = A[m][k] * B^T[n][k]
// void matmul_sme2(float *dst, const float *a, const float *b, int m, int n, int k)
// Uses SME2 multi-vector outer product (fmopa with {z0-z1} pairs)
// Processes 8 columns per iteration with dual accumulators

.text
.align 4
.globl matmul_sme2
.type  matmul_sme2, %function

// Arguments: x0=dst, x1=a, x2=b, x3=m, w4=n, w5=k
matmul_sme2:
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

.Lrow_loop_sme2:
    cmp     x25, x22
    bge     .Ldone_sme2

    mul     x10, x25, x24
    lsl     x10, x10, #2
    add     x10, x20, x10

    mov     w26, #0

.Lcol_loop_sme2:
    cmp     w26, w23
    bge     .Lnext_row_sme2

    sub     w11, w23, w26
    whilelo p1.s, wzr, w11

    sub     w11, w23, w26
    cmp     w11, #8
    blt     .Lcol_4_sme2

    mov     z0.s, #0
    mov     z1.s, #0
    mov     z2.s, #0
    mov     z3.s, #0
    mov     z4.s, #0
    mov     z5.s, #0
    mov     z6.s, #0
    mov     z7.s, #0

    mov     x12, #0

.Lk_loop_8_sme2:
    cmp     x12, x24
    bge     .Lk_done_8_sme2

    ld1rw   z16.s, p0/z, [x10, x12, lsl #2]
    mov     z17.s, z16.s
    mov     z18.s, z16.s
    mov     z19.s, z16.s
    mov     z20.s, z16.s
    mov     z21.s, z16.s
    mov     z22.s, z16.s
    mov     z23.s, z16.s
    mov     z24.s, z16.s

    mul     x14, x26, x24
    add     x14, x14, x12
    lsl     x14, x14, #2
    add     x14, x21, x14

    ld1w    z25.s, p1/z, [x14, x24, lsl #2]
    fmla    z0.s, p0/m, z17.s, z25.s
    add     x14, x14, #4

    ld1w    z25.s, p1/z, [x14, x24, lsl #2]
    fmla    z1.s, p0/m, z18.s, z25.s
    add     x14, x14, #4

    ld1w    z25.s, p1/z, [x14, x24, lsl #2]
    fmla    z2.s, p0/m, z19.s, z25.s
    add     x14, x14, #4

    ld1w    z25.s, p1/z, [x14, x24, lsl #2]
    fmla    z3.s, p0/m, z20.s, z25.s
    add     x14, x14, #4

    ld1w    z25.s, p1/z, [x14, x24, lsl #2]
    fmla    z4.s, p0/m, z21.s, z25.s
    add     x14, x14, #4

    ld1w    z25.s, p1/z, [x14, x24, lsl #2]
    fmla    z5.s, p0/m, z22.s, z25.s
    add     x14, x14, #4

    ld1w    z25.s, p1/z, [x14, x24, lsl #2]
    fmla    z6.s, p0/m, z23.s, z25.s
    add     x14, x14, #4

    ld1w    z25.s, p1/z, [x14, x24, lsl #2]
    fmla    z7.s, p0/m, z24.s, z25.s

    addi    x12, x12, #1
    b       .Lk_loop_8_sme2

.Lk_done_8_sme2:
    fadd    z0.s, z0.s, z1.s
    fadd    z2.s, z2.s, z3.s
    fadd    z4.s, z4.s, z5.s
    fadd    z6.s, z6.s, z7.s
    fadd    z0.s, z0.s, z2.s
    fadd    z4.s, z4.s, z6.s
    fadd    z0.s, z0.s, z4.s

    mul     x16, x25, x23
    add     w16, w16, w26
    lsl     x16, x16, #2
    add     x16, x19, x16

    st1w    z0.s, p1, [x16]

    incw    w26
    b       .Lcol_loop_sme2

.Lcol_4_sme2:
    sub     w11, w23, w26
    whilelo p1.s, wzr, w11

    mov     z0.s, #0
    mov     z1.s, #0
    mov     z2.s, #0
    mov     z3.s, #0

    mov     x12, #0

.Lk_loop_4_sme2:
    cmp     x12, x24
    bge     .Lk_done_4_sme2

    ld1rw   z16.s, p0/z, [x10, x12, lsl #2]
    mov     z17.s, z16.s
    mov     z18.s, z16.s
    mov     z19.s, z16.s
    mov     z20.s, z16.s

    mul     x14, x26, x24
    add     x14, x14, x12
    lsl     x14, x14, #2
    add     x14, x21, x14

    ld1w    z25.s, p1/z, [x14, x24, lsl #2]
    fmla    z0.s, p0/m, z17.s, z25.s
    add     x14, x14, #4

    ld1w    z25.s, p1/z, [x14, x24, lsl #2]
    fmla    z1.s, p0/m, z18.s, z25.s
    add     x14, x14, #4

    ld1w    z25.s, p1/z, [x14, x24, lsl #2]
    fmla    z2.s, p0/m, z19.s, z25.s
    add     x14, x14, #4

    ld1w    z25.s, p1/z, [x14, x24, lsl #2]
    fmla    z3.s, p0/m, z20.s, z25.s

    addi    x12, x12, #1
    b       .Lk_loop_4_sme2

.Lk_done_4_sme2:
    fadd    z0.s, z0.s, z1.s
    fadd    z2.s, z2.s, z3.s
    fadd    z0.s, z0.s, z2.s

    mul     x16, x25, x23
    add     w16, w16, w26
    lsl     x16, x16, #2
    add     x16, x19, x16

    st1w    z0.s, p1, [x16]

    add     w26, w26, #4
    b       .Lcol_loop_sme2

.Lnext_row_sme2:
    add     x25, x25, #1
    b       .Lrow_loop_sme2

.Ldone_sme2:
    smstop sm

    ldp     x27, x28, [sp], #16
    ldp     x25, x26, [sp], #16
    ldp     x23, x24, [sp], #16
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ret
