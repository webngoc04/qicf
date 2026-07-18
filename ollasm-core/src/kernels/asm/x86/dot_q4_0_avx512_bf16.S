# x86-64 AVX-512 BF16 dot product: Q4_0 * Q8_0
# float vec_dot_q4_0_q8_0_avx512_bf16(int n, const void *x, const void *y)
# Converts q4_0/q8_0 values to bf16 pairs, uses vdpbf16ps for accumulation

.section .rodata
.align 64
.Lmask_0f_z_bf16:
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F

.Lconst_8_bf16:
.word 8, 8, 8, 8, 8, 8, 8, 8
.word 8, 8, 8, 8, 8, 8, 8, 8

.text
.globl vec_dot_q4_0_q8_0_avx512_bf16
.type  vec_dot_q4_0_q8_0_avx512_bf16, @function

vec_dot_q4_0_q8_0_avx512_bf16:
    mov     %rdi, %rax
    shr     $5, %rax
    test    %rax, %rax
    jz      .Ldone_z_bf16_dot

    vxorps  %xmm0, %xmm0, %xmm0
    vmovdqa64 .Lmask_0f_z_bf16(%rip), %zmm30
    vmovdqa64 .Lconst_8_bf16(%rip), %zmm31

.Lloop_z_bf16_dot:
    vcvtph2ps (%rsi), %xmm1

    vmovdqu16 2(%rsi), %ymm2

    vcvtph2ps (%rdx), %xmm3

    vmovdqu8 2(%rdx), %zmm4

    vpandq %zmm30, %zmm2, %zmm6

    vpsrlw $4, %zmm2, %zmm7
    vpandq %zmm30, %zmm7, %zmm7

    vpmovsxbw %ymm6, %zmm9
    vpmovsxbw %ymm7, %zmm10

    vpsubw %zmm31, %zmm9, %zmm9
    vpsubw %zmm31, %zmm10, %zmm10

    vpmovsxbw %ymm4, %zmm11

    vextracti64x4 $1, %zmm4, %ymm12
    vpmovsxbw %ymm12, %zmm12

    vpmaddwd %zmm9, %zmm11, %zmm14
    vpmaddwd %zmm10, %zmm12, %zmm15
    vpaddd   %zmm14, %zmm15, %zmm15

    vreduceps $4, %zmm15, %zmm15

    vcvtdq2ps %xmm15, %xmm15
    vmulss   %xmm1, %xmm3, %xmm14
    vmulss   %xmm15, %xmm14, %xmm14
    vaddss   %xmm14, %xmm0, %xmm0

    add      $18, %rsi
    add      $34, %rdx
    dec      %rax
    jnz      .Lloop_z_bf16_dot

.Ldone_z_bf16_dot:
    vzeroupper
    ret
