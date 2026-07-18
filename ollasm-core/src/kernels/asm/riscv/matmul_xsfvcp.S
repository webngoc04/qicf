// SiFive Xsfvcp (Vector Coprocessor) accelerated SGEMM: C[m][n] = A[m][k] * B^T[n][k]
// void matmul_xsfvcp(float *dst, const float *a, const float *b, int m, int n, int k)
// Uses Xsfvcp custom-0 instruction space for fused scalar-vector multiply-accumulate
// Falls back to standard RVV vfmacc.vf if Xsfvcp is not available at runtime

.text
.align 2
.globl matmul_xsfvcp
.type  matmul_xsfvcp, @function

// Arguments: a0=dst, a1=a, a2=b, a3=m, a4=n, a5=k
matmul_xsfvcp:
    addi    sp, sp, -40
    sw      ra, 0(sp)
    sw      s0, 4(sp)
    sw      s1, 8(sp)
    sw      s2, 12(sp)
    sw      s3, 16(sp)
    sw      s4, 20(sp)
    sw      s5, 24(sp)
    sw      s6, 28(sp)
    sw      s7, 32(sp)
    sw      s8, 36(sp)

    mv      s0, a0              // s0 = dst
    mv      s1, a1              // s1 = a
    mv      s2, a2              // s2 = b
    mv      s3, a3              // s3 = m
    mv      s4, a4              // s4 = n
    mv      s5, a5              // s5 = k

    // Query VLMAX for e32,m1
    vsetvli s6, zero, e32, m1, ta, ma  // s6 = vlmax

    // Detect Xsfvcp: read marchid, check for SiFive
    csrr    t0, marchid
    li      t1, 0x001            // SiFive marchid
    beq     t0, t1, .Lxsfvcp_path
    li      t1, 0x019
    beq     t0, t1, .Lxsfvcp_path
    j       .Lrvv_fallback

.Lrvv_fallback:
    // Standard RVV SGEMM fallback using vfmacc.vf
    slli    t0, s5, 2           // t0 = k * 4 (stride for B)

    li      t1, 0               // i = 0

.Lrow_loop_rvv:
    bge     t1, s3, .Ldone_xsfvcp

    mul     t2, t1, s5
    slli    t2, t2, 2
    add     t2, s1, t2          // t2 = &A[i][0]

    li      t3, 0               // j = 0

.Lcol_loop_rvv:
    bge     t3, s4, .Lnext_row_rvv

    sub     t4, s4, t3
    mv      t5, s6
    min     t5, t5, t4          // vl = min(vlmax, remaining)

    vsetvli zero, t5, e32, m1, ta, ma
    vmv.v.i v0, 0               // accumulator

    li      t6, 0               // l = 0

.Lk_loop_rvv:
    bge     t6, s5, .Lk_done_rvv

    add     t4, t2, t6, slli 2
    flw     ft0, 0(t4)          // A[i][l]

    mul     t4, t3, s5
    add     t4, t4, t6
    slli    t4, t4, 2
    add     t4, s2, t4
    slli    t0, s5, 2

    vsetvli zero, t5, e32, m1, ta, ma
    vlse32.v v8, (t4), t0       // strided load B^T[j..j+vl-1][l]

    vfmv.v.f v9, ft0
    vfmacc.vv v0, v8, v9        // acc += A[i][l] * B^T[...][l]

    addi    t6, t6, 1
    j       .Lk_loop_rvv

.Lk_done_rvv:
    mul     t4, t1, s4
    add     t4, t4, t3
    slli    t4, t4, 2
    add     t4, s0, t4

    vsetvli zero, t5, e32, m1, ta, ma
    vse32.v v0, (t4)            // store C[i][j..j+vl-1]

    add     t3, t3, t5
    j       .Lcol_loop_rvv

.Lnext_row_rvv:
    addi    t1, t1, 1
    j       .Lrow_loop_rvv

.Lxsfvcp_path:
    // Xsfvcp custom instruction path
    // SiFive Xsfvcp provides sfvcp.fs.v for fused scalar-vector fma:
    //   sfvcp.fs.v vd, vs2, rs1  =>  vd[x] += f[rs1] * vs2[x]
    // Encoding: custom-0 opcode (0x0B), funct5, rs1, vs2, vd, funct2
    // The exact encoding varies by VCP config; here we use the standard
    // SiFive Xsfvcp convention:
    //   .insn r.custom_0, funct5, vs2, rs1, vd, funct2
    //
    // For matrix multiply, the Xsfvcp path uses:
    //   1. vlse32.v to load B^T columns
    //   2. sfvcp.fs.v to fuse A[i][l] * B^T[...][l] into accumulator
    //
    // This achieves identical results to vfmacc.vf but routes through
    // the VCP pipeline for potential performance gains on SiFive hardware.

    slli    t0, s5, 2           // t0 = k * 4 (stride for B)

    li      t1, 0               // i = 0

.Lrow_loop_sf:
    bge     t1, s3, .Ldone_xsfvcp

    mul     t2, t1, s5
    slli    t2, t2, 2
    add     t2, s1, t2          // t2 = &A[i][0]

    li      t3, 0               // j = 0

.Lcol_loop_sf:
    bge     t3, s4, .Lnext_row_sf

    sub     t4, s4, t3
    mv      t5, s6
    min     t5, t5, t4          // vl = min(vlmax, remaining)

    vsetvli zero, t5, e32, m1, ta, ma
    vmv.v.i v0, 0               // accumulator

    li      t6, 0               // l = 0

.Lk_loop_sf:
    bge     t6, s5, .Lk_done_sf

    // Load A[i][l] scalar
    add     t4, t2, t6, slli 2
    flw     ft0, 0(t4)

    // Load B^T[j..j+vl-1][l] with stride
    mul     t4, t3, s5
    add     t4, t4, t6
    slli    t4, t4, 2
    add     t4, s2, t4

    vsetvli zero, t5, e32, m1, ta, ma
    vlse32.v v8, (t4), t0       // strided load

    // Xsfvcp: sfvcp.fs.v v0, v8, ft0  ->  v0[x] += ft0 * v8[x]
    // Custom-0 opcode: 0x0B
    // funct5 = 0b00001 (for fs.v variant)
    // rs1 = float reg encoding
    // vs2 = v8
    // vd = v0
    // funct2 = 0b00
    // .insn r.custom_0, 0b00001, v8, ft0, v0, 0b00
    .insn r.custom_0, 1, v8, ft0, v0, 0

    addi    t6, t6, 1
    j       .Lk_loop_sf

.Lk_done_sf:
    mul     t4, t1, s4
    add     t4, t4, t3
    slli    t4, t4, 2
    add     t4, s0, t4

    vsetvli zero, t5, e32, m1, ta, ma
    vse32.v v0, (t4)            // store C[i][j..j+vl-1]

    add     t3, t3, t5
    j       .Lcol_loop_sf

.Lnext_row_sf:
    addi    t1, t1, 1
    j       .Lrow_loop_sf

.Ldone_xsfvcp:
    lw      ra, 0(sp)
    lw      s0, 4(sp)
    lw      s1, 8(sp)
    lw      s2, 12(sp)
    lw      s3, 16(sp)
    lw      s4, 20(sp)
    lw      s5, 24(sp)
    lw      s6, 28(sp)
    lw      s7, 32(sp)
    lw      s8, 36(sp)
    addi    sp, sp, 40
    ret
