# x86-64 AVX2 SGEMM: C[m][n] = A[m][k] * B^T[n][k]
# void matmul_avx2(float *dst, const float *a, const float *b, int m, int n, int k)
# Processes 4 output columns at a time, reusing A-row loads across columns.

.text
.globl matmul_avx2
.type  matmul_avx2, @function

# Arguments: rdi=dst, rsi=a, rdx=b, rcx=m, r8=n, r9=k
matmul_avx2:
    push    %rbp
    push    %rbx
    push    %r12
    push    %r13
    push    %r14
    push    %r15

    mov     %rcx, %r10          # r10 = m
    mov     %r8,  %r11          # r11 = n
    mov     %r9,  %r12          # r12 = k
    mov     %rdi, %r13          # r13 = dst
    mov     %rsi, %r14          # r14 = a
    mov     %rdx, %r15          # r15 = b

    xor     %rbp, %rbp          # i = 0

.Lrow_loop:
    cmp     %rbp, %r10
    jge     .Ldone

    # A_row_base = a + i * k
    mov     %rbp, %rax
    imul    %r12, %rax
    lea     (%r14,%rax,4), %rsi  # rsi = &A[i][0]

    xor     %rbx, %rbx          # j = 0

.Lcol_loop:
    mov     %rbx, %rcx
    cmp     %r11, %rbx
    jge     .Lnext_row

    # If fewer than 4 columns remain, do scalar tail
    mov     %r11, %rax
    sub     %rbx, %rax
    cmp     $4, %rax
    jl      .Lscalar_tail

    # Process 4 columns at a time: C[i][j..j+3]
    # acc0 = C[i][j], acc1 = C[i][j+1], acc2 = C[i][j+2], acc3 = C[i][j+3]
    vxorps  %ymm0, %ymm0, %ymm0
    vxorps  %ymm1, %ymm1, %ymm1
    vxorps  %ymm2, %ymm2, %ymm2
    vxorps  %ymm3, %ymm3, %ymm3

    xor     %rcx, %rcx          # l = 0

.Lk_loop_4:
    cmp     %rcx, %r12
    jle     .Lk_done_4

    # Load A[i][l..l+7] (8 floats)
    mov     %rcx, %rax
    shl     $2, %rax
    vmovups (%rsi,%rax), %ymm5  # ymm5 = A[i][l..l+7]

    # Load B^T[j][l..l+7] -> acc0
    mov     %rbx, %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %ymm6
    vfmadd231ps %ymm5, %ymm6, %ymm0

    # B^T[j+1][l..l+7] -> acc1
    lea     1(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %ymm6
    vfmadd231ps %ymm5, %ymm6, %ymm1

    # B^T[j+2][l..l+7] -> acc2
    lea     2(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %ymm6
    vfmadd231ps %ymm5, %ymm6, %ymm2

    # B^T[j+3][l..l+7] -> acc3
    lea     3(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %ymm6
    vfmadd231ps %ymm5, %ymm6, %ymm3

    add     $8, %rcx
    jmp     .Lk_loop_4

.Lk_done_4:
    # Horizontal sum each accumulator -> scalar
    vextractf128 $1, %ymm0, %xmm4
    vaddps  %xmm4, %xmm0, %xmm0
    vhaddps %xmm0, %xmm0, %xmm0
    vhaddps %xmm0, %xmm0, %xmm0

    vextractf128 $1, %ymm1, %xmm4
    vaddps  %xmm4, %xmm1, %xmm1
    vhaddps %xmm1, %xmm1, %xmm1
    vhaddps %xmm1, %xmm1, %xmm1

    vextractf128 $1, %ymm2, %xmm4
    vaddps  %xmm4, %xmm2, %xmm2
    vhaddps %xmm2, %xmm2, %xmm2
    vhaddps %xmm2, %xmm2, %xmm2

    vextractf128 $1, %ymm3, %xmm4
    vaddps  %xmm4, %xmm3, %xmm3
    vhaddps %xmm3, %xmm3, %xmm3
    vhaddps %xmm3, %xmm3, %xmm3

    # Store C[i][j..j+3]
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
    jmp     .Lcol_loop

.Lscalar_tail:
    # Process remaining 1-3 columns using scalar approach
    mov     %rbp, %rax
    imul    %r12, %rax
    shl     $2, %rax
    lea     (%r14,%rax), %rsi

    mov     %rbx, %rcx
.Ltail_col:
    cmp     %r11, %rcx
    jge     .Lnext_row

    vxorps  %ymm0, %ymm0, %ymm0
    xor     %rdx, %rdx

.Ltail_k:
    cmp     %rdx, %r12
    jle     .Ltail_store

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
    jmp     .Ltail_k

.Ltail_store:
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
    jmp     .Ltail_col

.Lnext_row:
    inc     %rbp
    jmp     .Lrow_loop

.Ldone:
    vzeroupper
    pop     %r15
    pop     %r14
    pop     %r13
    pop     %r12
    pop     %rbx
    pop     %rbp
    ret
