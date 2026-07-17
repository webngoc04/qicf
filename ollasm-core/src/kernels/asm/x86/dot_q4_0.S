# x86-64 AVX2 dot product: Q4_0 * Q8_0
# float vec_dot_q4_0_q8_0_avx2(int n, const olm_block_q4_0 *x, const olm_block_q8_0 *y)
# Each Q4_0 block: [d_f16(2B) | qs_nibbles(16B)] -> 32 elements
# Each Q8_0 block: [d_f16(2B) | qs_int8(32B)] -> 32 elements

.section .rodata
.align 32
.Lmask_0f:
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
.byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F

.text
.globl vec_dot_q4_0_q8_0_avx2
.type  vec_dot_q4_0_q8_0_avx2, @function

vec_dot_q4_0_q8_0_avx2:
    # rdi = n, rsi = x, rdx = y
    mov     %rdi, %rax
    shr     $5, %rax                     # nb = n / 32
    test    %rax, %rax
    jz      .Ldone

    vxorps  %xmm0, %xmm0, %xmm0          # float result accumulator
    vmovdqa .Lmask_0f(%rip), %xmm13      # nibble mask

.Lloop:
    # d_x = fp16 at (%rsi) -> f32
    vcvtph2ps (%rsi), %xmm1              # xmm1[0] = d_x

    # x qs: 16 nibble-packed bytes at 2(%rsi)
    vmovdqu  2(%rsi), %xmm2              # xmm2 = qs_x[0..15]

    # d_y = fp16 at (%rdx) -> f32
    vcvtph2ps (%rdx), %xmm3              # xmm3[0] = d_y

    # y qs: 32 int8 values at 2(%rdx)
    vmovdqu  2(%rdx), %ymm4              # ymm4 = qs_y[0..31]

    # Extract low nibbles from x: qs[i] & 0x0F
    vpand    %xmm13, %xmm2, %xmm6        # [l0..l15]

    # Extract high nibbles from x: (qs[i] >> 4) & 0x0F
    vpsrlw   $4, %xmm2, %xmm7
    vpand    %xmm13, %xmm7, %xmm7        # [h0..h15]

    # Sign-extend nibble bytes to 16-bit
    vpmovsxbw %xmm6, %ymm9               # l[0..15] -> 16-bit words
    vpmovsxbw %xmm7, %ymm10              # h[0..15] -> 16-bit words

    # Subtract 8 from each nibble value (16-bit)
    vpcmpeqw %ymm8, %ymm8, %ymm8
    vpsllw   $3, %ymm8, %ymm8            # ymm8 = [8]*16 (16-bit)
    vpsubw   %ymm8, %ymm9, %ymm9         # l_i - 8
    vpsubw   %ymm8, %ymm10, %ymm10       # h_i - 8

    # Sign-extend y qs bytes to 16-bit
    vpmovsxbw %xmm4, %ymm11              # y qs[0..15] -> 16-bit
    vextracti128 $1, %ymm4, %xmm12
    vpmovsxbw %xmm12, %ymm12             # y qs[16..31] -> 16-bit

    # Multiply-add: sum += (nibble-8) * qs_y
    vpmaddwd  %ymm9, %ymm11, %ymm14      # low * y[0..15] -> 32-bit partial sums
    vpmaddwd  %ymm10, %ymm12, %ymm15     # high * y[16..31] -> 32-bit partial sums
    vpaddd    %ymm14, %ymm15, %ymm15     # combine

    # Horizontal sum ymm15 -> scalar sumi
    vextracti128 $1, %ymm15, %xmm14
    vpaddd    %xmm14, %xmm15, %xmm15
    vphaddd   %xmm15, %xmm15, %xmm15
    vphaddd   %xmm15, %xmm15, %xmm15     # xmm15[0] = sumi (int32)

    # result += sumi * d_x * d_y  (as float)
    vcvtdq2ps %xmm15, %xmm15             # sumi -> float
    vmulss    %xmm1, %xmm3, %xmm14       # d_x * d_y
    vmulss    %xmm15, %xmm14, %xmm14     # sumi * d_x * d_y
    vaddss    %xmm14, %xmm0, %xmm0       # accumulate

    add       $18, %rsi                  # sizeof(olm_block_q4_0)
    add       $34, %rdx                  # sizeof(olm_block_q8_0)
    dec       %rax
    jnz       .Lloop

.Ldone:
    vzeroupper
    ret
