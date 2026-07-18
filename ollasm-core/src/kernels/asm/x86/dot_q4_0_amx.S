# x86-64 AMX dot product: Q4_0 * Q8_0
# float vec_dot_q4_0_q8_0_amx(int n, const void *x, const void *y)
# Uses Intel AMX-TILE: tileloadd, tdpbssd, tilestored

.section .rodata
.align 64
.Ltilecfg_dot:
.byte 1, 0, 0, 0
.byte 0, 0, 0, 0
.zero 8
.byte 1, 32, 0, 0
.byte 1, 32, 0, 0
.byte 1, 4, 0, 0
.zero 32

.Lmask_0f_amx:
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F

.Lc8_byte_amx:
.byte 8, 8, 8, 8, 8, 8, 8, 8
.byte 8, 8, 8, 8, 8, 8, 8, 8

.text
.globl vec_dot_q4_0_q8_0_amx
.type  vec_dot_q4_0_q8_0_amx, @function

vec_dot_q4_0_q8_0_amx:
    mov     %rdi, %rax
    shr     $5, %rax
    test    %rax, %rax
    jz      .Ldone_amx_dot

    push    %rbx
    push    %r12
    push    %r13

    mov     %rax, %r12
    mov     %rsi, %r13
    mov     %rdx, %rbx

    ldtilecfg .Ltilecfg_dot(%rip)

    vxorps  %xmm0, %xmm0, %xmm0
    movdqa  .Lmask_0f_amx(%rip), %xmm15

.Lloop_amx_dot:
    vcvtph2ps (%r13), %xmm1

    movdqu  2(%r13), %xmm2

    vcvtph2ps (%rbx), %xmm3

    sub     $64, %rsp

    movdqa  %xmm2, %xmm4
    pand    %xmm15, %xmm4
    movdqa  %xmm2, %xmm5
    psrlw   $4, %xmm5
    pand    %xmm15, %xmm5

    movdqa  .Lc8_byte_amx(%rip), %xmm6
    psubb   %xmm6, %xmm4
    psubb   %xmm6, %xmm5

    movdqu  %xmm4, (%rsp)
    movdqu  %xmm5, 16(%rsp)
    movdqu  2(%rbx), %xmm7
    movdqu  18(%rbx), %xmm8
    movdqu  %xmm7, 32(%rsp)
    movdqu  %xmm8, 48(%rsp)

    tileloadd (%rsp), %tmm0
    tileloadd 32(%rsp), %tmm1
    tilezero %tmm2
    tdpbssd %tmm1, %tmm0, %tmm2
    tilestored %tmm2, (%rsp)

    vmovd   (%rsp), %xmm9
    add     $64, %rsp

    vcvtdq2ps %xmm9, %xmm10
    vmulss  %xmm1, %xmm3, %xmm14
    vmulss  %xmm10, %xmm14, %xmm14
    vaddss  %xmm14, %xmm0, %xmm0

    add     $18, %r13
    add     $34, %rbx
    dec     %r12
    jnz     .Lloop_amx_dot

    pop     %r13
    pop     %r12
    pop     %rbx
.Ldone_amx_dot:
    ret
