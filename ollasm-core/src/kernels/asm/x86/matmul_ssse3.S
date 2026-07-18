# x86-64 SSE3 SGEMM: C[m][n] = A[m][k] * B^T[n][k]
# void matmul_ssse3(float *dst, const float *a, const float *b, int m, int n, int k)
# SSE3 with xmm registers (no SSSE3 instructions used — code is identical to matmul_sse.S)

.text
.globl matmul_ssse3
.type  matmul_ssse3, @function

# Arguments: rdi=dst, rsi=a, rdx=b, rcx=m, r8=n, r9=k
matmul_ssse3:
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

.Lrow_loop_ssse3:
    cmp     %rbp, %r10
    jge     .Ldone_ssse3

    mov     %rbp, %rax
    imul    %r12, %rax
    lea     (%r14,%rax,4), %rsi

    xor     %rbx, %rbx

.Lcol_loop_ssse3:
    cmp     %r11, %rbx
    jge     .Lnext_row_ssse3

    mov     %r11, %rax
    sub     %rbx, %rax
    cmp     $4, %rax
    jl      .Lscalar_tail_ssse3

    xorps   %xmm0, %xmm0
    xorps   %xmm1, %xmm1
    xorps   %xmm2, %xmm2
    xorps   %xmm3, %xmm3

    xor     %rcx, %rcx

.Lk_loop_4_ssse3:
    cmp     %rcx, %r12
    jle     .Lk_done_4_ssse3

    mov     %rcx, %rax
    shl     $2, %rax
    movups  (%rsi,%rax), %xmm5

    mov     %rbx, %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    movups  (%r15,%rax), %xmm6
    mulps   %xmm5, %xmm6
    addps   %xmm6, %xmm0

    lea     1(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    movups  (%r15,%rax), %xmm6
    mulps   %xmm5, %xmm6
    addps   %xmm6, %xmm1

    lea     2(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    movups  (%r15,%rax), %xmm6
    mulps   %xmm5, %xmm6
    addps   %xmm6, %xmm2

    lea     3(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    movups  (%r15,%rax), %xmm6
    mulps   %xmm5, %xmm6
    addps   %xmm6, %xmm3

    add     $4, %rcx
    jmp     .Lk_loop_4_ssse3

.Lk_done_4_ssse3:
    haddps  %xmm0, %xmm0
    haddps  %xmm0, %xmm0
    haddps  %xmm1, %xmm1
    haddps  %xmm1, %xmm1
    haddps  %xmm2, %xmm2
    haddps  %xmm2, %xmm2
    haddps  %xmm3, %xmm3
    haddps  %xmm3, %xmm3

    mov     %rbp, %rax
    imul    %r11, %rax
    add     %rbx, %rax
    shl     $2, %rax
    add     %r13, %rax
    movss   %xmm0, (%rax)
    movss   %xmm1, 4(%rax)
    movss   %xmm2, 8(%rax)
    movss   %xmm3, 12(%rax)

    add     $4, %rbx
    jmp     .Lcol_loop_ssse3

.Lscalar_tail_ssse3:
    mov     %rbp, %rax
    imul    %r12, %rax
    shl     $2, %rax
    lea     (%r14,%rax), %rsi

    mov     %rbx, %rcx
.Ltail_col_ssse3:
    cmp     %r11, %rcx
    jge     .Lnext_row_ssse3

    xorps   %xmm0, %xmm0
    xor     %rdx, %rdx

.Ltail_k_ssse3:
    cmp     %rdx, %r12
    jle     .Ltail_store_ssse3

    mov     %rdx, %rax
    shl     $2, %rax
    movss   (%rsi,%rax), %xmm1

    mov     %rcx, %rax
    imul    %r12, %rax
    add     %rdx, %rax
    shl     $2, %rax
    add     %r15, %rax
    movss   (%rax), %xmm2
    mulss   %xmm1, %xmm2
    addss   %xmm2, %xmm0

    inc     %rdx
    jmp     .Ltail_k_ssse3

.Ltail_store_ssse3:
    mov     %rbp, %rax
    imul    %r11, %rax
    add     %rcx, %rax
    shl     $2, %rax
    add     %r13, %rax
    movss   %xmm0, (%rax)

    inc     %rcx
    jmp     .Ltail_col_ssse3

.Lnext_row_ssse3:
    inc     %rbp
    jmp     .Lrow_loop_ssse3

.Ldone_ssse3:
    pop     %r15
    pop     %r14
    pop     %r13
    pop     %r12
    pop     %rbx
    pop     %rbp
    ret
