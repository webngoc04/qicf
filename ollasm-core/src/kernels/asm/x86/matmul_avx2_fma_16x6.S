# x86-64 AVX2+FMA3 SGEMM with register blocking: C[m][n] = A[m][k] * B^T[n][k]
# void matmul_avx2_fma_16x6(float *dst, const float *a, const float *b, int m, int n, int k)
# Processes 6 output columns, unrolled k loop, 6 accumulators

.text
.globl matmul_avx2_fma_16x6
.type  matmul_avx2_fma_16x6, @function

# Arguments: rdi=dst, rsi=a, rdx=b, rcx=m, r8=n, r9=k
matmul_avx2_fma_16x6:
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

.Lrow_loop_16x6:
    cmp     %rbp, %r10
    jge     .Ldone_16x6

    mov     %rbp, %rax
    imul    %r12, %rax
    lea     (%r14,%rax,4), %rsi

    xor     %rbx, %rbx

.Lcol_loop_16x6:
    cmp     %r11, %rbx
    jge     .Lnext_row_16x6

    mov     %r11, %rax
    sub     %rbx, %rax
    cmp     $6, %rax
    jl      .Lcol_rem_16x6

    vxorps  %ymm0, %ymm0, %ymm0
    vxorps  %ymm1, %ymm1, %ymm1
    vxorps  %ymm2, %ymm2, %ymm2
    vxorps  %ymm3, %ymm3, %ymm3
    vxorps  %ymm4, %ymm4, %ymm4
    vxorps  %ymm5, %ymm5, %ymm5

    xor     %rcx, %rcx

.Lk_loop_16x6:
    cmp     %rcx, %r12
    jle     .Lk_done_16x6

    mov     %rcx, %rax
    shl     $2, %rax
    vmovups (%rsi,%rax), %ymm15

    mov     %rbx, %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %ymm14
    vfmadd231ps %ymm15, %ymm14, %ymm0

    lea     1(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %ymm14
    vfmadd231ps %ymm15, %ymm14, %ymm1

    lea     2(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %ymm14
    vfmadd231ps %ymm15, %ymm14, %ymm2

    lea     3(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %ymm14
    vfmadd231ps %ymm15, %ymm14, %ymm3

    lea     4(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %ymm14
    vfmadd231ps %ymm15, %ymm14, %ymm4

    lea     5(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %ymm14
    vfmadd231ps %ymm15, %ymm14, %ymm5

    add     $8, %rcx
    jmp     .Lk_loop_16x6

.Lk_done_16x6:
    vextractf128 $1, %ymm0, %xmm6
    vaddps  %xmm6, %xmm0, %xmm0
    vhaddps %xmm0, %xmm0, %xmm0
    vhaddps %xmm0, %xmm0, %xmm0

    vextractf128 $1, %ymm1, %xmm6
    vaddps  %xmm6, %xmm1, %xmm1
    vhaddps %xmm1, %xmm1, %xmm1
    vhaddps %xmm1, %xmm1, %xmm1

    vextractf128 $1, %ymm2, %xmm6
    vaddps  %xmm6, %xmm2, %xmm2
    vhaddps %xmm2, %xmm2, %xmm2
    vhaddps %xmm2, %xmm2, %xmm2

    vextractf128 $1, %ymm3, %xmm6
    vaddps  %xmm6, %xmm3, %xmm3
    vhaddps %xmm3, %xmm3, %xmm3
    vhaddps %xmm3, %xmm3, %xmm3

    vextractf128 $1, %ymm4, %xmm6
    vaddps  %xmm6, %xmm4, %xmm4
    vhaddps %xmm4, %xmm4, %xmm4
    vhaddps %xmm4, %xmm4, %xmm4

    vextractf128 $1, %ymm5, %xmm6
    vaddps  %xmm6, %xmm5, %xmm5
    vhaddps %xmm5, %xmm5, %xmm5
    vhaddps %xmm5, %xmm5, %xmm5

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

    add     $6, %rbx
    jmp     .Lcol_loop_16x6

.Lcol_rem_16x6:
    cmp     $4, %rax
    jl      .Lscalar_tail_16x6

    vxorps  %ymm0, %ymm0, %ymm0
    vxorps  %ymm1, %ymm1, %ymm1
    vxorps  %ymm2, %ymm2, %ymm2
    vxorps  %ymm3, %ymm3, %ymm3

    xor     %rcx, %rcx

.Lk_loop_rem4_16x6:
    cmp     %rcx, %r12
    jle     .Lk_done_rem4_16x6

    mov     %rcx, %rax
    shl     $2, %rax
    vmovups (%rsi,%rax), %ymm15

    mov     %rbx, %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %ymm14
    vfmadd231ps %ymm15, %ymm14, %ymm0

    lea     1(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %ymm14
    vfmadd231ps %ymm15, %ymm14, %ymm1

    lea     2(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %ymm14
    vfmadd231ps %ymm15, %ymm14, %ymm2

    lea     3(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %ymm14
    vfmadd231ps %ymm15, %ymm14, %ymm3

    add     $8, %rcx
    jmp     .Lk_loop_rem4_16x6

.Lk_done_rem4_16x6:
    vextractf128 $1, %ymm0, %xmm6
    vaddps  %xmm6, %xmm0, %xmm0
    vhaddps %xmm0, %xmm0, %xmm0
    vhaddps %xmm0, %xmm0, %xmm0
    vextractf128 $1, %ymm1, %xmm6
    vaddps  %xmm6, %xmm1, %xmm1
    vhaddps %xmm1, %xmm1, %xmm1
    vhaddps %xmm1, %xmm1, %xmm1
    vextractf128 $1, %ymm2, %xmm6
    vaddps  %xmm6, %xmm2, %xmm2
    vhaddps %xmm2, %xmm2, %xmm2
    vhaddps %xmm2, %xmm2, %xmm2
    vextractf128 $1, %ymm3, %xmm6
    vaddps  %xmm6, %xmm3, %xmm3
    vhaddps %xmm3, %xmm3, %xmm3
    vhaddps %xmm3, %xmm3, %xmm3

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
    jmp     .Lcol_loop_16x6

.Lscalar_tail_16x6:
    mov     %rbp, %rax
    imul    %r12, %rax
    shl     $2, %rax
    lea     (%r14,%rax), %rsi

    mov     %rbx, %rcx
.Ltail_col_16x6:
    cmp     %r11, %rcx
    jge     .Lnext_row_16x6

    vxorps  %ymm0, %ymm0, %ymm0
    xor     %rdx, %rdx

.Ltail_k_16x6:
    cmp     %rdx, %r12
    jle     .Ltail_store_16x6

    mov     %rdx, %rax
    shl     $2, %rax
    vmovups (%rsi,%rax), %ymm1

    mov     %rcx, %rax
    imul    %r12, %rax
    add     %rdx, %rax
    shl     $2, %rax
    add     %r15, %rax
    vmovups (%rax), %ymm2
    vfmadd231ps %ymm1, %ymm2, %ymm0

    add     $8, %rdx
    jmp     .Ltail_k_16x6

.Ltail_store_16x6:
    vextractf128 $1, %ymm0, %xmm1
    vaddps  %xmm1, %xmm0, %xmm0
    vhaddps %xmm0, %xmm0, %xmm0
    vhaddps %xmm0, %xmm0, %xmm0

    mov     %rbp, %rax
    imul    %r11, %rax
    add     %rcx, %rax
    shl     $2, %rax
    add     %r13, %rax
    vmovss  %xmm0, (%rax)

    inc     %rcx
    jmp     .Ltail_col_16x6

.Lnext_row_16x6:
    inc     %rbp
    jmp     .Lrow_loop_16x6

.Ldone_16x6:
    vzeroupper
    pop     %r15
    pop     %r14
    pop     %r13
    pop     %r12
    pop     %rbx
    pop     %rbp
    ret
