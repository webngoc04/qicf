# x86-64 F16C+SSE4.1 dot product: Q4_0 * Q8_0
# float vec_dot_q4_0_q8_0_sse(int n, const void *x, const void *y)
# Uses vcvtph2ps (F16C/AVX) for half-precision load + SSE4.1 pmovsxbw/pmaddwd/phaddd

.section .rodata
.align 16
.Lmask_0f_sse:
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F

.text
.globl vec_dot_q4_0_q8_0_sse
.type  vec_dot_q4_0_q8_0_sse, @function

vec_dot_q4_0_q8_0_sse:
    mov     %rdi, %rax
    shr     $5, %rax
    test    %rax, %rax
    jz      .Ldone_sse_dot

    xorps   %xmm0, %xmm0
    movdqa  .Lmask_0f_sse(%rip), %xmm13

.Lloop_sse_dot:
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

    pmovsxbw %xmm6, %xmm9
    pmovsxbw %xmm7, %xmm10

    pcmpeqw %xmm8, %xmm8
    psllw   $3, %xmm8
    psubw   %xmm8, %xmm9
    psubw   %xmm8, %xmm10

    pmovsxbw %xmm4, %xmm11
    pmovsxbw %xmm5, %xmm12

    pmaddwd %xmm9, %xmm11
    pmaddwd %xmm10, %xmm12
    paddd   %xmm11, %xmm12

    movdqa  %xmm12, %xmm11
    psrldq  $8, %xmm11
    paddd   %xmm11, %xmm12
    movdqa  %xmm12, %xmm11
    psrldq  $4, %xmm11
    paddd   %xmm11, %xmm12

    cvtdq2ps %xmm12, %xmm15
    mulss   %xmm1, %xmm3
    mulss   %xmm15, %xmm3
    addss   %xmm3, %xmm0

    add     $18, %rsi
    add     $34, %rdx
    dec     %rax
    jnz     .Lloop_sse_dot

.Ldone_sse_dot:
    ret
