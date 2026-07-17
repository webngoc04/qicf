// ARM NEON dotprod Q4_0 * Q8_0 dot product
// float vec_dot_q4_0_q8_0_neon_dotprod(int n, const void *x, const void *y)
// Uses SDOT (signed dot product) from ARM v8.2+ dotprod extension

.text
.align 4
.globl vec_dot_q4_0_q8_0_neon_dotprod
.type  vec_dot_q4_0_q8_0_neon_dotprod, %function

vec_dot_q4_0_q8_0_neon_dotprod:
    lsr     x3, x0, #5
    cbz     x3, .Ldone_ndot

    fmov    s0, #0.0
    movi    v6.16b, #0x0F
    movi    v7.16b, #8

.Lloop_ndot:
    ldr     h1, [x1]
    fcvt    s1, h1

    add     x4, x1, #2
    ld1     {v2.16b}, [x4]

    ldr     h3, [x2]
    fcvt    s3, h3

    add     x5, x2, #2
    ld1     {v4.16b}, [x5]
    add     x5, x2, #18
    ld1     {v5.16b}, [x5]

    and     v16.16b, v2.16b, v6.16b
    ushr    v17.16b, v2.16b, #4
    and     v17.16b, v17.16b, v6.16b

    ssub    v16.16b, v16.16b, v7.16b
    ssub    v17.16b, v17.16b, v7.16b

    sxtl    v18.8h, v16.8b
    sxtl2   v19.8h, v16.16b
    sxtl    v20.8h, v17.8b
    sxtl2   v21.8h, v17.16b

    sxtl    v22.8h, v4.8b
    sxtl2   v23.8h, v4.16b
    sxtl    v24.8h, v5.8b
    sxtl2   v25.8h, v5.16b

    movi    v26.4s, #0
    sdot    v26.4s, v18.4h, v22.4h
    sdot    v26.4s, v19.4h, v23.4h
    sdot    v26.4s, v20.4h, v24.4h
    sdot    v26.4s, v21.4h, v25.4h

    addv    s27, v26.4s
    scvtf   s27, s27

    fmul    s28, s1, s3
    fmul    s27, s27, s28
    fadd    s0, s0, s27

    add     x1, x1, #18
    add     x2, x2, #34
    sub     x3, x3, #1
    cbnz    x3, .Lloop_ndot

.Ldone_ndot:
    ret
