// ARM SVE Q4_0 * Q8_0 dot product
// float vec_dot_q4_0_q8_0_sve(int n, const void *x, const void *y)
// Scalable Vector Extension - vector-length agnostic

.text
.align 4
.globl vec_dot_q4_0_q8_0_sve
.type  vec_dot_q4_0_q8_0_sve, %function

vec_dot_q4_0_q8_0_sve:
    lsr     x3, x0, #5
    cbz     x3, .Ldone_sve_dot

    ptrue   p0.b
    fmov    s0, #0.0

    mov     z1.b, #0
    mov     z2.b, #0

.Lloop_sve_dot:
    ldr     h3, [x1]
    fcvt    s3, h3

    add     x4, x1, #2
    ld1b    z4.b, p0/z, [x4]

    ldr     h5, [x2]
    fcvt    s5, h5

    add     x5, x2, #2
    ld1b    z6.b, p0/z, [x5]
    add     x5, x2, #18
    ld1b    z7.b, p0/z, [x5]

    mov     z8.b, #0x0F
    and     z9.b, p0/m, z4.b, z8.b
    lsr     z10.b, z4.b, #4
    and     z10.b, p0/m, z10.b, z8.b

    mov     z11.b, #8
    sub     z9.b, z9.b, z11.b
    sub     z10.b, z10.b, z11.b

    sxtb    z12.h, p0/m, z9.b
    sxtb    z13.h, p0/m, z10.b
    sxtb    z14.h, p0/m, z6.b
    sxtb    z15.h, p0/m, z7.b

    mul     z12.h, z12.h, z14.h
    mul     z13.h, z13.h, z15.h

    mov     z8.s, #0
    saddv   d8, p0, z12.h
    saddv   d9, p0, z13.h

    fmov    w6, s8
    fmov    w7, s9
    add     w6, w6, w7
    scvtf   s16, w6

    fmul    s17, s3, s5
    fmul    s16, s16, s17
    fadd    s0, s0, s16

    add     x1, x1, #18
    add     x2, x2, #34
    sub     x3, x3, #1
    cbnz    x3, .Lloop_sve_dot

.Ldone_sve_dot:
    ret
