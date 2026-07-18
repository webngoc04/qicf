# x86-64 AVX2+FMA SGEMM (AMX tile config vestigial): C[m][n] = A[m][k] * B^T[n][k]
# void matmul_amx(float *dst, const float *a, const float *b, int m, int n, int k)
# Uses AVX2 vfmadd231ps with vestigial ldtilecfg — does NOT implement AMX tdpbf16ps

.section .rodata
.align 64
.Ltilecfg_matmul:
.byte 1, 0, 0, 0
.byte 0, 0, 0, 0
.zero 8
.byte 16, 32, 0, 0
.byte 16, 32, 0, 0
.byte 16, 16, 0, 0
.zero 32

.text
.globl matmul_amx
.type  matmul_amx, @function

# Arguments: rdi=dst, rsi=a, rdx=b, rcx=m, r8=n, r9=k
matmul_amx:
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

    ldtilecfg .Ltilecfg_matmul(%rip)

    xor     %rbp, %rbp

.Lrow_loop_amx:
    cmp     %rbp, %r10
    jge     .Ldone_amx

    mov     %rbp, %rax
    imul    %r12, %rax
    lea     (%r14,%rax,4), %rsi

    xor     %rbx, %rbx

.Lcol_loop_amx:
    cmp     %r11, %rbx
    jge     .Lnext_row_amx

    mov     %r11, %rax
    sub     %rbx, %rax
    cmp     $4, %rax
    jl      .Lscalar_tail_amx

    vxorps  %ymm0, %ymm0, %ymm0
    vxorps  %ymm1, %ymm1, %ymm1
    vxorps  %ymm2, %ymm2, %ymm2
    vxorps  %ymm3, %ymm3, %ymm3

    xor     %rcx, %rcx

.Lk_loop_amx:
    cmp     %rcx, %r12
    jle     .Lk_done_amx

    mov     %rcx, %rax
    shl     $2, %rax
    vmovups (%rsi,%rax), %ymm5

    mov     %rbx, %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %ymm6
    vfmadd231ps %ymm5, %ymm6, %ymm0

    lea     1(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %ymm6
    vfmadd231ps %ymm5, %ymm6, %ymm1

    lea     2(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %ymm6
    vfmadd231ps %ymm5, %ymm6, %ymm2

    lea     3(%rbx), %rax
    imul    %r12, %rax
    add     %rcx, %rax
    shl     $2, %rax
    vmovups (%r15,%rax), %ymm6
    vfmadd231ps %ymm5, %ymm6, %ymm3

    add     $8, %rcx
    jmp     .Lk_loop_amx

.Lk_done_amx:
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
    jmp     .Lcol_loop_amx

.Lscalar_tail_amx:
    mov     %rbp, %rax
    imul    %r12, %rax
    shl     $2, %rax
    lea     (%r14,%rax), %rsi

    mov     %rbx, %rcx
.Ltail_col_amx:
    cmp     %r11, %rcx
    jge     .Lnext_row_amx

    vxorps  %ymm0, %ymm0, %ymm0
    xor     %rdx, %rdx

.Ltail_k_amx:
    cmp     %rdx, %r12
    jle     .Ltail_store_amx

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
    jmp     .Ltail_k_amx

.Ltail_store_amx:
    mov     %rbp, %rax
    imul    %r11, %rax
    add     %rcx, %rax
    shl     $2, %rax
    add     %r13, %rax
    vmovss  %xmm0, (%rax)

    inc     %rcx
    jmp     .Ltail_col_amx

.Lnext_row_amx:
    inc     %rbp
    jmp     .Lrow_loop_amx

.Ldone_amx:
    vzeroupper
    pop     %r15
    pop     %r14
    pop     %r13
    pop     %r12
    pop     %rbx
    pop     %rbp
    ret
