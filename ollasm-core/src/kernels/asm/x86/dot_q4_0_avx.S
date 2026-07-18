# x86-64 AVX dot product: Q4_0 * Q8_0
# float vec_dot_q4_0_q8_0_avx(int n, const void *x, const void *y)
# AVX 128-bit VEX encoding, processes all 32 elements per block

.section .rodata
.align 16
.Lmask_0f_avx_dot:
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F

.text
.globl vec_dot_q4_0_q8_0_avx
.type  vec_dot_q4_0_q8_0_avx, @function

vec_dot_q4_0_q8_0_avx:
    mov     %rdi, %rax
    shr     $5, %rax
    test    %rax, %rax
    jz      .Ldone_avx_dot

    vxorps  %xmm0, %xmm0, %xmm0
    vmovdqa .Lmask_0f_avx_dot(%rip), %xmm13

.Lloop_avx_dot:
    vcvtph2ps (%rsi), %xmm1

    vmovdqu 2(%rsi), %xmm2

    vcvtph2ps (%rdx), %xmm3

    vmovdqu 2(%rdx), %xmm4
    vmovdqu 18(%rdx), %xmm5

    vpand   %xmm13, %xmm2, %xmm6
    vpsrlw  $4, %xmm2, %xmm7
    vpand   %xmm13, %xmm7, %xmm7

    vpmovsxbw %xmm6, %xmm9
    vpshufd $0x4E, %xmm6, %xmm6
    vpmovsxbw %xmm6, %xmm10

    vpmovsxbw %xmm7, %xmm11
    vpshufd $0x4E, %xmm7, %xmm7
    vpmovsxbw %xmm7, %xmm12

    vpcmpeqw %xmm8, %xmm8, %xmm8
    vpsllw  $3, %xmm8, %xmm8
    vpsubw  %xmm8, %xmm9, %xmm9
    vpsubw  %xmm8, %xmm10, %xmm10
    vpsubw  %xmm8, %xmm11, %xmm11
    vpsubw  %xmm8, %xmm12, %xmm12

    vpmovsxbw %xmm4, %xmm14
    vpshufd $0x4E, %xmm4, %xmm4
    vpmovsxbw %xmm4, %xmm15
    vpmaddwd %xmm9, %xmm14, %xmm14
    vpmaddwd %xmm10, %xmm15, %xmm15
    vpaddd   %xmm14, %xmm15, %xmm15

    vpmovsxbw %xmm5, %xmm14
    vpshufd $0x4E, %xmm5, %xmm5
    vpmovsxbw %xmm5, %xmm9
    vpmaddwd %xmm11, %xmm14, %xmm14
    vpmaddwd %xmm12, %xmm9, %xmm9
    vpaddd   %xmm14, %xmm9, %xmm9
    vpaddd   %xmm15, %xmm9, %xmm9

    vphaddd  %xmm9, %xmm9, %xmm9
    vphaddd  %xmm9, %xmm9, %xmm9

    vcvtdq2ps %xmm9, %xmm15
    vmulss   %xmm1, %xmm3, %xmm14
    vmulss   %xmm15, %xmm14, %xmm14
    vaddss   %xmm14, %xmm0, %xmm0

    add      $18, %rsi
    add      $34, %rdx
    dec      %rax
    jnz      .Lloop_avx_dot

.Ldone_avx_dot:
    vzeroupper
    ret
