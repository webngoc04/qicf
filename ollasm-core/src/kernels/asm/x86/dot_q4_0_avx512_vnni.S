# x86-64 AVX-512 VNNI dot product: Q4_0 * Q8_0
# float vec_dot_q4_0_q8_0_avx512_vnni(int n, const void *x, const void *y)
# Uses vpdpbusd zmm (512-bit), two blocks per iteration

.section .rodata
.align 64
.Lmask_0f_z_vnni:
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F

.Lconst_1_z_vnni:
.byte 1, 1, 1, 1, 1, 1, 1, 1
.byte 1, 1, 1, 1, 1, 1, 1, 1
.byte 1, 1, 1, 1, 1, 1, 1, 1
.byte 1, 1, 1, 1, 1, 1, 1, 1
.byte 1, 1, 1, 1, 1, 1, 1, 1
.byte 1, 1, 1, 1, 1, 1, 1, 1
.byte 1, 1, 1, 1, 1, 1, 1, 1
.byte 1, 1, 1, 1, 1, 1, 1, 1

.text
.globl vec_dot_q4_0_q8_0_avx512_vnni
.type  vec_dot_q4_0_q8_0_avx512_vnni, @function

vec_dot_q4_0_q8_0_avx512_vnni:
    mov     %rdi, %rax
    shr     $5, %rax
    test    %rax, %rax
    jz      .Ldone_z_vnni_dot

    vxorps  %xmm0, %xmm0, %xmm0
    vmovdqa64 .Lmask_0f_z_vnni(%rip), %zmm30
    vmovdqa64 .Lconst_1_z_vnni(%rip), %zmm31

.Lloop_z_vnni_dot:
    vcvtph2ps (%rsi), %xmm1

    vmovdqu 2(%rsi), %ymm2

    vcvtph2ps (%rdx), %xmm3

    vmovdqu8 2(%rdx), %zmm4

    vpandq %zmm30, %zmm2, %zmm5
    vpsrlw $4, %zmm2, %zmm6
    vpandq %zmm30, %zmm6, %zmm6

    vinserti64x4 $1, %ymm6, %zmm5, %zmm5

    vpxord %zmm7, %zmm7, %zmm7
    vpdpbusd %zmm4, %zmm5, %zmm7
    vpdpbusd %zmm4, %zmm31, %zmm5

    vpslld $3, %zmm5, %zmm5
    vpsubd %zmm5, %zmm7, %zmm7

    vreduceps $4, %zmm7, %zmm7

    vcvtdq2ps %xmm7, %xmm15
    vmulss  %xmm1, %xmm3, %xmm14
    vmulss  %xmm15, %xmm14, %xmm14
    vaddss  %xmm14, %xmm0, %xmm0

    add     $18, %rsi
    add     $34, %rdx
    dec     %rax
    jnz     .Lloop_z_vnni_dot

.Ldone_z_vnni_dot:
    vzeroupper
    ret
