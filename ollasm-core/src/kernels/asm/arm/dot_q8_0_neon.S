// ARM NEON Q8_0 * Q8_0 dot product (symmetric quantized)
// float vec_dot_q8_0_q8_0_neon(int n, const olm_block_q8_0 *x, const olm_block_q8_0 *y)
// Each Q8_0 block: [d_f16(2B) | qs_int8(32B)] -> 32 elements
// Uses smull/smlal for widening multiply-accumulate

.text
.align 4
.globl vec_dot_q8_0_q8_0_neon
.type  vec_dot_q8_0_q8_0_neon, %function

vec_dot_q8_0_q8_0_neon:
    lsr     x3, x0, #5
    cbz     x3, .Ldone_q8dot

    fmov    s0, #0.0

    movi    v6.4s, #0
    movi    v7.4s, #0

.Lloop_q8dot:
    ldr     h1, [x1]
    fcvt    s1, h1

    add     x4, x1, #2
    ld1     {v2.16b}, [x4]
    add     x4, x1, #18
    ld1     {v3.16b}, [x4]

    ldr     h4, [x2]
    fcvt    s4, h4

    add     x5, x2, #2
    ld1     {v5.16b}, [x5]
    add     x5, x2, #18
    ld1     {v6.16b}, [x5]

    // Sign-extend x qs to 16-bit
    sxtl    v16.8h, v2.8b
    sxtl2   v17.8h, v2.16b
    sxtl    v18.8h, v3.8b
    sxtl2   v19.8h, v3.16b

    // Sign-extend y qs to 16-bit
    sxtl    v20.8h, v5.8b
    sxtl2   v21.8h, v5.16b
    sxtl    v22.8h, v6.8b
    sxtl2   v23.8h, v6.16b

    // Widen multiply-accumulate: 16-bit -> 32-bit
    smlal   v24.4s, v16.4h, v20.4h
    smlal2  v24.4s, v16.8h, v20.8h
    smlal   v24.4s, v17.4h, v21.4h
    smlal2  v24.4s, v17.8h, v21.8h
    smlal   v24.4s, v18.4h, v22.4h
    smlal2  v24.4s, v18.8h, v22.8h
    smlal   v24.4s, v19.4h, v23.4h
    smlal2  v24.4s, v19.8h, v23.8h

    // Sum int32 accumulator
    addv    s25, v24.4s
    scvtf   s25, s25

    // result += sumi * d_x * d_y
    fmul    s26, s1, s4
    fmul    s25, s25, s26
    fadd    s0, s0, s25

    add     x1, x1, #34
    add     x2, x2, #34
    sub     x3, x3, #1
    cbnz    x3, .Lloop_q8dot

.Ldone_q8dot:
    ret
