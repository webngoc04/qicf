// ARM SVE2 Q4_0 * Q8_0 dot product
// float vec_dot_q4_0_q8_0_sve2(int n, const void *x, const void *y)
// Uses SVE2 widening multiply-accumulate (smlalb/smlalt) and
// signed unpack (sunpklo/sunpkhi) for nibble dequantization

.text
.align 4
.globl vec_dot_q4_0_q8_0_sve2
.type  vec_dot_q4_0_q8_0_sve2, %function

vec_dot_q4_0_q8_0_sve2:
    lsr     x3, x0, #5
    cbz     x3, .Ldone_sve2_dot

    ptrue   p0.b
    fmov    s0, #0.0
    mov     z0.s, #0

.Lloop_sve2_dot:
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

    mov     z6.b, #0x0F
    and     z7.b, p0/m, z2.b, z6.b
    lsr     z8.b, z2.b, #4
    and     z8.b, p0/m, z8.b, z6.b

    mov     z9.b, #8
    sub     z7.b, z7.b, z9.b
    sub     z8.b, z8.b, z9.b

    // SVE2: sunpklo/sunpkhi - widen bytes to halfwords
    sunpklo z10.h, z7.b           // low nibbles [l0..l7]
    sunpkhi z11.h, z7.b           // low nibbles [l8..l15]
    sunpklo z12.h, z8.b           // high nibbles [h0..h7]
    sunpkhi z13.h, z8.b           // high nibbles [h8..h15]
    sunpklo z14.h, z4.b           // Q8_0 first half [y0..y7]
    sunpkhi z15.h, z4.b           // Q8_0 first half [y8..y15]
    sunpklo z16.h, z5.b           // Q8_0 second half [y16..y23]
    sunpkhi z17.h, z5.b           // Q8_0 second half [y24..y31]

    // SVE2: smlalb/smlalt - widening multiply-accumulate 16-bit → 32-bit
    smlalb  z0.s, z10.h, z14.h
    smlalt  z0.s, z10.h, z14.h
    smlalb  z0.s, z11.h, z15.h
    smlalt  z0.s, z11.h, z15.h
    smlalb  z0.s, z12.h, z16.h
    smlalt  z0.s, z12.h, z16.h
    smlalb  z0.s, z13.h, z17.h
    smlalt  z0.s, z13.h, z17.h

    saddv   d18, p0, z0.s
    fmov    w6, d18
    scvtf   s18, w6

    fmul    s19, s1, s3
    fmul    s18, s18, s19
    fadd    s0, s0, s18

    add     x1, x1, #18
    add     x2, x2, #34
    sub     x3, x3, #1
    cbnz    x3, .Lloop_sve2_dot

.Ldone_sve2_dot:
    ret
