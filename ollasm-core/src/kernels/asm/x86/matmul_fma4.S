# x86-64 AMD FMA4 SGEMM: C[m][n] = A[m][k] * B^T[n][k]
# void matmul_fma4(float *dst, const float *a, const float *b, int m, int n, int k)
# AMD Bulldozer/Piledriver/Steamroller FMA4: vfmaddps dest, src1, src2, src3
# Note: FMA4 uses 4-operand form: vfmaddps dst, srcA, srcB, srcC (dst = srcA*srcB + srcC)
# Compatible with gcc -mfma4 flag

.text
.globl matmul_fma4
.type  matmul_fma4, @function

# Arguments: rdi=dst, rsi=a, rdx=b, rcx=m, r8=n, r9=k
matmul_fma4:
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

.Lrow_loop_fma4:
    cmp     %rbp, %r10
    jge     .Ldone_fma4

    mov     %rbp, %rax
    imul    %r12, %rax
    lea     (%r14,%rax,4), %rsi

    xor     %rbx, %rbx

.Lcol_loop_fma4:
    cmp     %r11, %rbx
    jge     .Lnext_row_fma4

    mov     %r11, %rax
    sub     %rbx, %rax
    cmp     $4, %rax
    jl      .Lscalar_tail_fma4

    vxorps  %xmm0, %xmm0, %xmm0
    vxorps  %xmm1, %xmm1, %xmm1
    vxorps  %xmm2, %xmm2, %xmm2
    vxorps  %xmm3, %xmm3, %xmm3

    xor     %rcx, %rcx

.Lk_loop_4_fma4:
    cmp     %rcx, %r12
    jle     .Lk_done_4_fma4

    mov     %rcx, %rax
    shl     $2, %rax
    vmovups (%rsi,%rax), %xmm5

    mov     %rbx, %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %xmm6
    vfmaddps %xmm0, %xmm5, %xmm6, %xmm0

    lea     1(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %xmm6
    vfmaddps %xmm1, %xmm5, %xmm6, %xmm1

    lea     2(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %xmm6
    vfmaddps %xmm2, %xmm5, %xmm6, %xmm2

    lea     3(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %xmm6
    vfmaddps %xmm3, %xmm5, %xmm6, %xmm3

    add     $4, %rcx
    jmp     .Lk_loop_4_fma4

.Lk_done_4_fma4:
    vhaddps %xmm0, %xmm0, %xmm0
    vhaddps %xmm0, %xmm0, %xmm0
    vhaddps %xmm1, %xmm1, %xmm1
    vhaddps %xmm1, %xmm1, %xmm1
    vhaddps %xmm2, %xmm2, %xmm2
    vhaddps %xmm2, %xmm2, %xmm2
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
    jmp     .Lcol_loop_fma4

.Lscalar_tail_fma4:
    mov     %rbp, %rax
    imul    %r12, %rax
    shl     $2, %rax
    lea     (%r14,%rax), %rsi

    mov     %rbx, %rcx
.Ltail_col_fma4:
    cmp     %r11, %rcx
    jge     .Lnext_row_fma4

    vxorps  %xmm0, %xmm0, %xmm0
    xor     %rdx, %rdx

.Ltail_k_fma4:
    cmp     %rdx, %r12
    jle     .Ltail_store_fma4

    mov     %rdx, %rax
    shl     $2, %rax
    vmovss  (%rsi,%rax), %xmm1

    mov     %rcx, %rax
    imul    %r12, %rax
    add     %rdx, %rax
    shl     $2, %rax
    add     %r15, %rax
    vmovss  (%rax), %xmm2
    vfmaddss %xmm0, %xmm1, %xmm2, %xmm0

    inc     %rdx
    jmp     .Ltail_k_fma4

.Ltail_store_fma4:
    mov     %rbp, %rax
    imul    %r11, %rax
    add     %rcx, %rax
    shl     $2, %rax
    add     %r13, %rax
    vmovss  %xmm0, (%rax)

    inc     %rcx
    jmp     .Ltail_col_fma4

.Lnext_row_fma4:
    inc     %rbp
    jmp     .Lrow_loop_fma4

.Ldone_fma4:
    pop     %r15
    pop     %r14
    pop     %r13
    pop     %r12
    pop     %rbx
    pop     %rbp
    ret
