# x86-64 AVX-512 FP32 SGEMM: C[m][n] = A[m][k] * B^T[n][k]
# void matmul_avx512_fp16(float *dst, const float *a, const float *b, int m, int n, int k)
# Uses vfmadd231ps zmm (FP32) — does NOT implement AVX-512 FP16 vfmaddcph/csh

.text
.globl matmul_avx512_fp16
.type  matmul_avx512_fp16, @function

# Arguments: rdi=dst, rsi=a, rdx=b, rcx=m, r8=n, r9=k
matmul_avx512_fp16:
    push    %rbp
    push    %rbx
    push    %r12
    push    %r13
    push    %r14
    push    %r15

    mov     %rcx, %r10
    mov     %r8,  %r11
    mov     %r9,  %r12
    mov     %rdi, %r13
    mov     %rsi, %r14
    mov     %rdx, %r15

    xor     %rbp, %rbp

.Lrow_loop_z_fp16:
    cmp     %rbp, %r10
    jge     .Ldone_z_fp16

    mov     %rbp, %rax
    imul    %r12, %rax
    lea     (%r14,%rax,4), %rsi

    xor     %rbx, %rbx

.Lcol_loop_z_fp16:
    cmp     %r11, %rbx
    jge     .Lnext_row_z_fp16

    mov     %r11, %rax
    sub     %rbx, %rax
    cmp     $8, %rax
    jl      .Lcol_4_z_fp16

    vxorps  %zmm0, %zmm0, %zmm0
    vxorps  %zmm1, %zmm1, %zmm1
    vxorps  %zmm2, %zmm2, %zmm2
    vxorps  %zmm3, %zmm3, %zmm3
    vxorps  %zmm4, %zmm4, %zmm4
    vxorps  %zmm5, %zmm5, %zmm5
    vxorps  %zmm6, %zmm6, %zmm6
    vxorps  %zmm7, %zmm7, %zmm7

    xor     %rcx, %rcx

.Lk_loop_8_z_fp16:
    cmp     %rcx, %r12
    jle     .Lk_done_8_z_fp16

    mov     %rcx, %rax
    shl     $2, %rax
    vmovups (%rsi,%rax), %zmm16

    mov     %rbx, %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %zmm17
    vfmadd231ps %zmm16, %zmm17, %zmm0

    lea     1(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %zmm17
    vfmadd231ps %zmm16, %zmm17, %zmm1

    lea     2(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %zmm17
    vfmadd231ps %zmm16, %zmm17, %zmm2

    lea     3(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %zmm17
    vfmadd231ps %zmm16, %zmm17, %zmm3

    lea     4(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %zmm17
    vfmadd231ps %zmm16, %zmm17, %zmm4

    lea     5(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %zmm17
    vfmadd231ps %zmm16, %zmm17, %zmm5

    lea     6(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %zmm17
    vfmadd231ps %zmm16, %zmm17, %zmm6

    lea     7(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %zmm17
    vfmadd231ps %zmm16, %zmm17, %zmm7

    add     $16, %rcx
    jmp     .Lk_loop_8_z_fp16

.Lk_done_8_z_fp16:
    vreduceps $4, %zmm0, %zmm0
    vreduceps $4, %zmm1, %zmm1
    vreduceps $4, %zmm2, %zmm2
    vreduceps $4, %zmm3, %zmm3
    vreduceps $4, %zmm4, %zmm4
    vreduceps $4, %zmm5, %zmm5
    vreduceps $4, %zmm6, %zmm6
    vreduceps $4, %zmm7, %zmm7

    mov     %rbp, %rax
    imul    %r11, %rax
    add     %rbx, %rax
    shl     $2, %rax
    add     %r13, %rax
    vmovss  %xmm0, (%rax)
    vmovss  %xmm1, 4(%rax)
    vmovss  %xmm2, 8(%rax)
    vmovss  %xmm3, 12(%rax)
    vmovss  %xmm4, 16(%rax)
    vmovss  %xmm5, 20(%rax)
    vmovss  %xmm6, 24(%rax)
    vmovss  %xmm7, 28(%rax)

    add     $8, %rbx
    jmp     .Lcol_loop_z_fp16

.Lcol_4_z_fp16:
    cmp     $4, %rax
    jl      .Lscalar_tail_z_fp16

    vxorps  %zmm0, %zmm0, %zmm0
    vxorps  %zmm1, %zmm1, %zmm1
    vxorps  %zmm2, %zmm2, %zmm2
    vxorps  %zmm3, %zmm3, %zmm3

    xor     %rcx, %rcx

.Lk_loop_4_z_fp16:
    cmp     %rcx, %r12
    jle     .Lk_done_4_z_fp16

    mov     %rcx, %rax
    shl     $2, %rax
    vmovups (%rsi,%rax), %zmm16

    mov     %rbx, %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %zmm17
    vfmadd231ps %zmm16, %zmm17, %zmm0

    lea     1(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %zmm17
    vfmadd231ps %zmm16, %zmm17, %zmm1

    lea     2(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %zmm17
    vfmadd231ps %zmm16, %zmm17, %zmm2

    lea     3(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %zmm17
    vfmadd231ps %zmm16, %zmm17, %zmm3

    add     $16, %rcx
    jmp     .Lk_loop_4_z_fp16

.Lk_done_4_z_fp16:
    vreduceps $4, %zmm0, %zmm0
    vreduceps $4, %zmm1, %zmm1
    vreduceps $4, %zmm2, %zmm2
    vreduceps $4, %zmm3, %zmm3

    mov     %rbp, %rax
    imul    %r11, %rax
    add     %rbx, %rax
    shl     $2, %rax
    add     %r13, %rax
    vmovss  %xmm0, (%rax)
    vmovss  %xmm1, 4(%rax)
    vmovss  %xmm2, 8(%rax)
    vmovss  %xmm3, 12(%rax)

    add     $4, %rbx
    jmp     .Lcol_loop_z_fp16

.Lscalar_tail_z_fp16:
    mov     %rbp, %rax
    imul    %r12, %rax
    shl     $2, %rax
    lea     (%r14,%rax), %rsi

    mov     %rbx, %rcx
.Ltail_col_z_fp16:
    cmp     %r11, %rcx
    jge     .Lnext_row_z_fp16

    vxorps  %zmm0, %zmm0, %zmm0
    xor     %rdx, %rdx

.Ltail_k_z_fp16:
    cmp     %rdx, %r12
    jle     .Ltail_store_z_fp16

    mov     %rdx, %rax
    shl     $2, %rax
    vmovss  (%rsi,%rax), %xmm1

    mov     %rcx, %rax
    imul    %r12, %rax
    add     %rdx, %rax
    shl     $2, %rax
    add     %r15, %rax
    vmovss  (%rax), %xmm2
    vfmadd231ss %xmm1, %xmm2, %xmm0

    inc     %rdx
    jmp     .Ltail_k_z_fp16

.Ltail_store_z_fp16:
    mov     %rbp, %rax
    imul    %r11, %rax
    add     %rcx, %rax
    shl     $2, %rax
    add     %r13, %rax
    vmovss  %xmm0, (%rax)

    inc     %rcx
    jmp     .Ltail_col_z_fp16

.Lnext_row_z_fp16:
    inc     %rbp
    jmp     .Lrow_loop_z_fp16

.Ldone_z_fp16:
    vzeroupper
    pop     %r15
    pop     %r14
    pop     %r13
    pop     %r12
    pop     %rbx
    pop     %rbp
    ret
