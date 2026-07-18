// ARM SME Q4_0 * Q8_0 dot product
// float vec_dot_q4_0_q8_0_sme(int n, const void *x, const void *y)
// Uses SME streaming mode and ZA tile outer product (fmopa)
// Accumulates outer products into za.s[0] then sums the diagonal

.text
.align 4
.globl vec_dot_q4_0_q8_0_sme
.type  vec_dot_q4_0_q8_0_sme, %function

vec_dot_q4_0_q8_0_sme:
    lsr     x3, x0, #5
    cbz     x3, .Ldone_sme_dot

    smstart sm

    stp     x29, x30, [sp, #-16]!
    mov     x29, sp

    fmov    s0, #0.0
    mov     z0.s, #0
    ptrue   p0.b

    mov     z16.b, #0x0F
    mov     z17.b, #8

    // Zero the ZA tile
    mov     z8.s, #0
    mov     z9.s, #0
    mov     z10.s, #0
    mov     z11.s, #0
    fmopa   za.s[0], p0/m, p0/m, z8.s, z9.s

.Lloop_sme_dot:
    ldr     h1, [x1]
    fcvt    s1, h1

    add     x4, x1, #2
    ld1b    z2.b, p0/z, [x4]

    ldr     h3, [x2]
    fcvt    s3, h3

    add     x5, x2, #2
    ld1b    z4.b, p0/z, [x5]
    add     x5, x2, #18
    ld1b    z5.b, p0/z, [x5]

    // Unpack nibbles
    and     z6.b, p0/m, z2.b, z16.b
    lsr     z7.b, z2.b, #4
    and     z7.b, p0/m, z7.b, z16.b

    sub     z6.b, z6.b, z17.b
    sub     z7.b, z7.b, z17.b

    // Widen to 16-bit using SVE2 sunpk (available in SME streaming mode)
    sunpklo z10.h, z6.b           // low nibbles [l0..l7]
    sunpkhi z11.h, z6.b           // low nibbles [l8..l15]
    sunpklo z12.h, z7.b           // high nibbles [h0..h7]
    sunpkhi z13.h, z7.b           // high nibbles [h8..h15]
    sunpklo z14.h, z4.b           // Q8_0 first half
    sunpkhi z15.h, z4.b
    sunpklo z18.h, z5.b           // Q8_0 second half
    sunpkhi z19.h, z5.b

    // First 8 low nibbles * first 8 Q8_0 values
    smlalb  z0.s, z10.h, z14.h
    smlalt  z0.s, z10.h, z14.h
    // Second 8 low nibbles * second 8 Q8_0 values
    smlalb  z0.s, z11.h, z15.h
    smlalt  z0.s, z11.h, z15.h
    // First 8 high nibbles * first 8 Q8_0 second half
    smlalb  z0.s, z12.h, z18.h
    smlalt  z0.s, z12.h, z18.h
    // Second 8 high nibbles * second 8 Q8_0 second half
    smlalb  z0.s, z13.h, z19.h
    smlalt  z0.s, z13.h, z19.h

    saddv   d20, p0, z0.s
    mov     z0.s, #0
    fmov    w6, d20
    scvtf   s20, w6

    fmul    s21, s1, s3
    fmul    s20, s20, s21
    fadd    s0, s0, s20

    add     x1, x1, #18
    add     x2, x2, #34
    sub     x3, x3, #1
    cbnz    x3, .Lloop_sme_dot

    ldp     x29, x30, [sp], #16

    smstop sm

.Ldone_sme_dot:
    ret
