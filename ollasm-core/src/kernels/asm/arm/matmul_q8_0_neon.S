// ARM NEON Q8_0 * Q8_0 matrix multiply (symmetric quantized, no dequant)
// void matmul_q8_0_neon(float *dst, const void *a_q8, const void *b_q8, int m, int n, int k)
// Directly multiplies Q8_0 blocks without intermediate dequantization
// Each Q8_0 block: [d_f16(2B) | qs_int8(32B)]

.text
.align 4
.globl matmul_q8_0_neon
.type  matmul_q8_0_neon, %function

// Arguments: x0=dst, x1=a_q8, x2=b_q8, x3=m, w4=n, w5=k
matmul_q8_0_neon:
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

.Lrow_loop_q8:
    cmp     x25, x22
    bge     .Ldone_q8

    mov     w26, #0

.Lcol_loop_q8:
    cmp     w26, w23
    bge     .Lnext_row_q8

    movi    v0.4s, #0
    mov     w28, #0

    // Load d from first x block (row i, k-block 0)
    mul     x15, x25, w27
    mov     x10, x20
    add     x10, x10, x15, lsl #5
    add     x10, x10, x15, lsl #1

    // Load d from first y block (col j, k-block 0)
    mul     x15, x26, w27
    mov     x11, x21
    add     x11, x11, x15, lsl #5
    add     x11, x11, x15, lsl #1

    ldr     h4, [x10]
    fcvt    s4, h4
    ldr     h5, [x11]
    fcvt    s5, h5

.Lk_loop_q8:
    cmp     w28, w27
    bge     .Lk_done_q8

    // Block index
    mul     x15, x25, w27
    add     x15, x15, w28
    mov     x10, x20
    add     x10, x10, x15, lsl #5
    add     x10, x10, x15, lsl #1

    mul     x15, x26, w27
    add     x15, x15, w28
    mov     x11, x21
    add     x11, x11, x15, lsl #5
    add     x11, x11, x15, lsl #1

    // Load qs of x block (32 int8 values)
    add     x12, x10, #2
    ld1     {v16.16b}, [x12]
    add     x12, x10, #18
    ld1     {v17.16b}, [x12]

    // Load qs of y block (32 int8 values)
    add     x13, x11, #2
    ld1     {v18.16b}, [x13]
    add     x13, x11, #18
    ld1     {v19.16b}, [x13]

    // Sign-extend all to 16-bit
    sxtl    v20.8h, v16.8b
    sxtl2   v21.8h, v16.16b
    sxtl    v22.8h, v17.8b
    sxtl2   v23.8h, v17.16b
    sxtl    v24.8h, v18.8b
    sxtl2   v25.8h, v18.16b
    sxtl    v26.8h, v19.8b
    sxtl2   v27.8h, v19.16b

    // Multiply-accumulate into 32-bit
    smlal   v0.4s, v20.4h, v24.4h
    smlal2  v0.4s, v20.8h, v24.8h
    smlal   v0.4s, v21.4h, v25.4h
    smlal2  v0.4s, v21.8h, v25.8h
    smlal   v0.4s, v22.4h, v26.4h
    smlal2  v0.4s, v22.8h, v26.8h
    smlal   v0.4s, v23.4h, v27.4h
    smlal2  v0.4s, v23.8h, v27.8h

    add     w28, w28, #1
    b       .Lk_loop_q8

.Lk_done_q8:
    addv    s0, v0.4s
    scvtf   s0, s0
    fmul    s0, s0, s4
    fmul    s0, s0, s5

    mul     x16, x25, x23
    add     w16, w16, w26
    add     x16, x19, x16, lsl #2
    st1     {v0.s}[0], [x16]

    add     w26, w26, #1
    b       .Lcol_loop_q8

.Lnext_row_q8:
    add     x25, x25, #1
    b       .Lrow_loop_q8

.Ldone_q8:
    ldp     x27, x28, [sp], #16
    ldp     x25, x26, [sp], #16
    ldp     x23, x24, [sp], #16
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ret
