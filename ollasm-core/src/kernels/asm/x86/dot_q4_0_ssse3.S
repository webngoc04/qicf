# x86-64 F16C+SSSE3 dot product: Q4_0 * Q8_0
# float vec_dot_q4_0_q8_0_ssse3(int n, const void *x, const void *y)
# Uses vcvtph2ps (F16C/AVX) + pshufb nibble lookup for sign adjustment

.section .rodata
.align 16
.Lmask_0f_ssse3:
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F

.Lnibble_to_signed:
.byte 248, 249, 250, 251, 252, 253, 254, 255
.byte   0,   1,   2,   3,   4,   5,   6,   7

.text
.globl vec_dot_q4_0_q8_0_ssse3
.type  vec_dot_q4_0_q8_0_ssse3, @function

vec_dot_q4_0_q8_0_ssse3:
    mov     %rdi, %rax
    shr     $5, %rax
    test    %rax, %rax
    jz      .Ldone_ssse3_dot

    xorps   %xmm0, %xmm0
    movdqa  .Lmask_0f_ssse3(%rip), %xmm13
    movdqa  .Lnibble_to_signed(%rip), %xmm8

.Lloop_ssse3_dot:
    vcvtph2ps (%rsi), %xmm1

    movdqu  2(%rsi), %xmm2

    vcvtph2ps (%rdx), %xmm3

    movdqu  2(%rdx), %xmm4
    movdqu  18(%rdx), %xmm5

    movdqa  %xmm2, %xmm6
    pand    %xmm13, %xmm6
    movdqa  %xmm6, %xmm7
    pshufb  %xmm8, %xmm7
    pmovsxbw %xmm7, %xmm9

    movdqa  %xmm6, %xmm7
    punpckhqdq %xmm7, %xmm7
    pshufb  %xmm8, %xmm7
    pmovsxbw %xmm7, %xmm10

    movdqa  %xmm2, %xmm6
    psrlw   $4, %xmm6
    pand    %xmm13, %xmm6
    movdqa  %xmm6, %xmm11
    pshufb  %xmm8, %xmm11
    pmovsxbw %xmm11, %xmm11

    movdqa  %xmm6, %xmm12
    punpckhqdq %xmm12, %xmm12
    pshufb  %xmm8, %xmm12
    pmovsxbw %xmm12, %xmm12

    pmovsxbw %xmm4, %xmm14
    pmovsxbw %xmm5, %xmm15

    movdqa  %xmm4, %xmm6
    punpckhqdq %xmm6, %xmm6
    pmovsxbw %xmm6, %xmm6

    movdqa  %xmm5, %xmm7
    punpckhqdq %xmm7, %xmm7
    pmovsxbw %xmm7, %xmm7

    pmaddwd %xmm9, %xmm14
    pmaddwd %xmm10, %xmm6
    paddd   %xmm14, %xmm6
    pmaddwd %xmm11, %xmm15
    pmaddwd %xmm12, %xmm7
    paddd   %xmm15, %xmm7
    paddd   %xmm6, %xmm7

    movdqa  %xmm7, %xmm6
    psrldq  $8, %xmm6
    paddd   %xmm6, %xmm7
    movdqa  %xmm7, %xmm6
    psrldq  $4, %xmm6
    paddd   %xmm6, %xmm7

    cvtdq2ps %xmm7, %xmm15
    mulss   %xmm1, %xmm3
    mulss   %xmm15, %xmm3
    addss   %xmm3, %xmm0

    add     $18, %rsi
    add     $34, %rdx
    dec     %rax
    jnz     .Lloop_ssse3_dot

.Ldone_ssse3_dot:
    ret
