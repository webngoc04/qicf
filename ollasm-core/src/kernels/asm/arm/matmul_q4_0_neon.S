// ARM NEON Q4_0 * Q8_0 matrix multiply (quantized, no dequant)
// void matmul_q4_0_neon(float *dst, const void *a_q4, const void *b_q8, int m, int n, int k)
// Directly multiplies Q4_0 * Q8_0 blocks without intermediate dequantization

.text
.align 4
.globl matmul_q4_0_neon
.type  matmul_q4_0_neon, %function

// Arguments: x0=dst, x1=a_q4, x2=b_q8, x3=m, w4=n, w5=k
matmul_q4_0_neon:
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

    lsr     w27, w24, #5

    mov     x25, #0

.Lrow_loop_q4:
    cmp     x25, x22
    bge     .Ldone_q4

    mov     w26, #0

.Lcol_loop_q4:
    cmp     w26, w23
    bge     .Lnext_row_q4

    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0

    movi    v6.16b, #0x0F
    movi    v7.16b, #8

    mov     w28, #0

.Lk_loop_q4:
    cmp     w28, w27
    bge     .Lk_done_q4

    mul     x15, x25, w27
    add     x15, x15, w28
    mov     x10, x20
    add     x10, x10, x15, lsl #4
    add     x10, x10, x15, lsl #1

    mul     x15, x26, w27
    add     x15, x15, w28
    mov     x11, x21
    add     x11, x11, x15, lsl #5
    add     x11, x11, x15, lsl #1
    add     x11, x11, x15, lsl #0

    ldr     h4, [x10]
    fcvt    s4, h4
    ldr     h5, [x11]
    fcvt    s5, h5

    add     x12, x10, #2
    ld1     {v16.16b}, [x12]

    add     x13, x11, #2
    ld1     {v17.16b}, [x13]
    add     x13, x11, #18
    ld1     {v18.16b}, [x13]

    and     v19.16b, v16.16b, v6.16b
    ushr    v20.16b, v16.16b, #4
    and     v20.16b, v20.16b, v6.16b

    ssub    v19.16b, v19.16b, v7.16b
    ssub    v20.16b, v20.16b, v7.16b

    sxtl    v21.8h, v19.8b
    sxtl2   v22.8h, v19.16b
    sxtl    v23.8h, v20.8b
    sxtl2   v24.8h, v20.16b

    sxtl    v25.8h, v17.8b
    sxtl2   v26.8h, v17.16b
    sxtl    v27.8h, v18.8b
    sxtl2   v28.8h, v18.16b

    smlal   v0.4s, v21.4h, v25.4h
    smlal2  v0.4s, v21.8h, v25.8h
    smlal   v0.4s, v22.4h, v26.4h
    smlal2  v0.4s, v22.8h, v26.8h
    smlal   v1.4s, v23.4h, v27.4h
    smlal2  v1.4s, v23.8h, v27.8h
    smlal   v1.4s, v24.4h, v28.4h
    smlal2  v1.4s, v24.8h, v28.8h

    add     w28, w28, #1
    b       .Lk_loop_q4

.Lk_done_q4:
    add     v0.4s, v0.4s, v1.4s
    addv    s0, v0.4s
    scvtf   s0, s0
    fmul    s0, s0, s4
    fmul    s0, s0, s5

    mul     x16, x25, x23
    add     w16, w16, w26
    add     x16, x19, x16, lsl #2
    st1     {v0.s}[0], [x16]

    add     w26, w26, #1
    b       .Lcol_loop_q4

.Lnext_row_q4:
    add     x25, x25, #1
    b       .Lrow_loop_q4

.Ldone_q4:
    ldp     x27, x28, [sp], #16
    ldp     x25, x26, [sp], #16
    ldp     x23, x24, [sp], #16
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ret
