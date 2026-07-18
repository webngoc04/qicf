# x86-64 AVX-VNNI dot product: Q4_0 * Q8_0
# float vec_dot_q4_0_q8_0_avxvnni(int n, const void *x, const void *y)
# Uses vpdpbusd ymm: unsigned nibble * signed byte -> int32 accumulation

.section .rodata
.align 32
.Lmask_0f_avxvnni:
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F

.Lconst_1_avxvnni:
.byte 1, 1, 1, 1, 1, 1, 1, 1
.byte 1, 1, 1, 1, 1, 1, 1, 1
.byte 1, 1, 1, 1, 1, 1, 1, 1
.byte 1, 1, 1, 1, 1, 1, 1, 1

.text
.globl vec_dot_q4_0_q8_0_avxvnni
.type  vec_dot_q4_0_q8_0_avxvnni, @function

vec_dot_q4_0_q8_0_avxvnni:
    mov     %rdi, %rax
    shr     $5, %rax
    test    %rax, %rax
    jz      .Ldone_avxvnni_dot

    vxorps  %xmm0, %xmm0, %xmm0
    vmovdqa .Lmask_0f_avxvnni(%rip), %xmm13
    vmovdqa .Lconst_1_avxvnni(%rip), %ymm14

.Lloop_avxvnni_dot:
    vcvtph2ps (%rsi), %xmm1

    vmovdqu 2(%rsi), %xmm2

    vcvtph2ps (%rdx), %xmm3

    vmovdqu 2(%rdx), %ymm4

    vpand   %xmm13, %xmm2, %xmm5
    vpsrlw  $4, %xmm2, %xmm6
    vpand   %xmm13, %xmm6, %xmm6

    vinserti128 $1, %xmm6, %ymm5, %ymm5

    vpxor   %ymm7, %ymm7, %ymm7
    vpdpbusd %ymm4, %ymm5, %ymm7
    vpdpbusd %ymm4, %ymm14, %ymm5

    vpslld  $3, %ymm5, %ymm5
    vpsubd  %ymm5, %ymm7, %ymm7

    vextracti128 $1, %ymm7, %xmm6
    vpaddd  %xmm6, %xmm7, %xmm7
    vphaddd %xmm7, %xmm7, %xmm7
    vphaddd %xmm7, %xmm7, %xmm7

    vcvtdq2ps %xmm7, %xmm15
    vmulss  %xmm1, %xmm3, %xmm14
    vmulss  %xmm15, %xmm14, %xmm14
    vaddss  %xmm14, %xmm0, %xmm0

    add     $18, %rsi
    add     $34, %rdx
    dec     %rax
    jnz     .Lloop_avxvnni_dot

.Ldone_avxvnni_dot:
    ret
