# x86-64 F16C+SSE2 dot product: Q4_0 * Q8_0
# float vec_dot_q4_0_q8_0_sse2(int n, const void *x, const void *y)
# Uses vcvtph2ps (F16C/AVX) for half-precision load + SSE2 arithmetic — NOT SSE2-only

.section .rodata
.align 16
.Lmask_0f_sse2:
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F

.text
.globl vec_dot_q4_0_q8_0_sse2
.type  vec_dot_q4_0_q8_0_sse2, @function

vec_dot_q4_0_q8_0_sse2:
    mov     %rdi, %rax
    shr     $5, %rax
    test    %rax, %rax
    jz      .Ldone_sse2_dot

    xorps   %xmm0, %xmm0
    movdqa  .Lmask_0f_sse2(%rip), %xmm13

.Lloop_sse2_dot:
    vcvtph2ps (%rsi), %xmm1

    movdqu  2(%rsi), %xmm2

    vcvtph2ps (%rdx), %xmm3

    movdqu  2(%rdx), %xmm4
    movdqu  18(%rdx), %xmm5

    pand    %xmm13, %xmm2
    movdqa  %xmm2, %xmm6

    movdqu  2(%rsi), %xmm2
    psrlw   $4, %xmm2
    pand    %xmm13, %xmm2
    movdqa  %xmm2, %xmm7

    pxor    %xmm8, %xmm8

    movdqa  %xmm6, %xmm9
    punpcklbw %xmm8, %xmm9
    psllw   $8, %xmm9
    psraw   $8, %xmm9

    movdqa  %xmm6, %xmm10
    punpckhbw %xmm8, %xmm10
    psllw   $8, %xmm10
    psraw   $8, %xmm10

    movdqa  %xmm7, %xmm11
    punpcklbw %xmm8, %xmm11
    psllw   $8, %xmm11
    psraw   $8, %xmm11

    movdqa  %xmm7, %xmm12
    punpckhbw %xmm8, %xmm12
    psllw   $8, %xmm12
    psraw   $8, %xmm12

    pcmpeqw %xmm8, %xmm8
    psllw   $3, %xmm8
    psubw   %xmm8, %xmm9
    psubw   %xmm8, %xmm10
    psubw   %xmm8, %xmm11
    psubw   %xmm8, %xmm12

    pxor    %xmm8, %xmm8

    movdqa  %xmm4, %xmm14
    punpcklbw %xmm8, %xmm14
    psllw   $8, %xmm14
    psraw   $8, %xmm14

    movdqa  %xmm4, %xmm15
    punpckhbw %xmm8, %xmm15
    psllw   $8, %xmm15
    psraw   $8, %xmm15

    pmaddwd %xmm9, %xmm14
    pmaddwd %xmm10, %xmm15
    paddd   %xmm14, %xmm15

    movdqa  %xmm5, %xmm14
    punpcklbw %xmm8, %xmm14
    psllw   $8, %xmm14
    psraw   $8, %xmm14

    movdqa  %xmm5, %xmm9
    punpckhbw %xmm8, %xmm9
    psllw   $8, %xmm9
    psraw   $8, %xmm9

    pmaddwd %xmm11, %xmm14
    pmaddwd %xmm12, %xmm9
    paddd   %xmm14, %xmm9
    paddd   %xmm15, %xmm9

    movdqa  %xmm9, %xmm14
    psrldq  $8, %xmm14
    paddd   %xmm14, %xmm9
    movdqa  %xmm9, %xmm14
    psrldq  $4, %xmm14
    paddd   %xmm14, %xmm9

    cvtdq2ps %xmm9, %xmm9
    mulss   %xmm1, %xmm3
    mulss   %xmm9, %xmm3
    addss   %xmm3, %xmm0

    add     $18, %rsi
    add     $34, %rdx
    dec     %rax
    jnz     .Lloop_sse2_dot

.Ldone_sse2_dot:
    ret
