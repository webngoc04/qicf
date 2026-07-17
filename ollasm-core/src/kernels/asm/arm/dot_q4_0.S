// ARM NEON dot product: Q4_0 * Q8_0
// float vec_dot_q4_0_q8_0_neon(int n, const olm_block_q4_0 *x, const olm_block_q8_0 *y)
// Each Q4_0 block: [d_f16(2B) | qs_nibbles(16B)] -> 32 elements
// Each Q8_0 block: [d_f16(2B) | qs_int8(32B)] -> 32 elements

.text
.align 4
.globl vec_dot_q4_0_q8_0_neon
.type  vec_dot_q4_0_q8_0_neon, %function

vec_dot_q4_0_q8_0_neon:
    // x0 = n, x1 = x, x2 = y
    lsr     x3, x0, #5            // nb = n / 32
    cbz     x3, .Ldone

    fmov    s0, #0.0              // float result accumulator

.Lloop:
    // Load x block: d (f16) at offset 0, qs (16B) at offset 2
    ldr     h1, [x1]              // d_x as f16
    fcvt    s1, h1                // d_x as f32

    add     x4, x1, #2
    ld1     {v2.16b}, [x4]        // qs_x[0..15] (nibble-packed)

    // Load y block: d (f16) at offset 0, qs (32B) at offset 2
    ldr     h3, [x2]              // d_y as f16
    fcvt    s3, h3                // d_y as f32

    add     x5, x2, #2
    ld1     {v4.16b}, [x5]        // qs_y[0..15] (int8)
    add     x5, x2, #18
    ld1     {v5.16b}, [x5]        // qs_y[16..31] (int8)

    // Dequantize x: extract nibbles
    movi    v6.16b, #0x0F
    and     v7.16b, v2.16b, v6.16b  // low nibbles [l0..l15]
    ushr    v8.16b, v2.16b, #4      // high nibbles
    and     v8.16b, v8.16b, v6.16b  // [h0..h15]

    // Subtract 8 from each byte
    movi    v9.16b, #8
    ssub    v7.16b, v7.16b, v9.16b  // l_i - 8
    ssub    v8.16b, v8.16b, v9.16b  // h_i - 8

    // Sign-extend to 16-bit
    sxtl    v10.8h, v7.8b          // low nibbles (lower 8)
    sxtl2   v11.8h, v7.16b         // low nibbles (upper 8)
    sxtl    v12.8h, v8.8b          // high nibbles (lower 8)
    sxtl2   v13.8h, v8.16b         // high nibbles (upper 8)

    // Sign-extend y qs to 16-bit
    sxtl    v14.8h, v4.8b          // y qs[0..7]
    sxtl2   v15.8h, v4.16b         // y qs[8..15]
    sxtl    v16.8h, v5.8b          // y qs[16..23]
    sxtl2   v17.8h, v5.16b         // y qs[24..31]

    // Multiply and accumulate into 32-bit
    smlal   v18.4s, v10.4h, v14.4h   // l[0..3] * y[0..3]
    smlal2  v18.4s, v10.8h, v14.8h   // l[4..7] * y[4..7]
    smlal   v18.4s, v11.4h, v15.4h   // l[8..11] * y[8..11]
    smlal2  v18.4s, v11.8h, v15.8h   // l[12..15] * y[12..15]
    smlal   v18.4s, v12.4h, v16.4h   // h[0..3] * y[16..19]
    smlal2  v18.4s, v12.8h, v16.8h   // h[4..7] * y[20..23]
    smlal   v18.4s, v13.4h, v17.4h   // h[8..11] * y[24..27]
    smlal2  v18.4s, v13.8h, v17.8h   // h[12..15] * y[28..31]

    // Sum int32 accumulator
    addv    s19, v18.4s            // sumi = sum of all 4 lanes
    scvtf   s19, s19               // sumi -> float

    // result += sumi * d_x * d_y
    fmul    s20, s1, s3            // d_x * d_y
    fmul    s19, s19, s20          // sumi * d_x * d_y
    fadd    s0, s0, s19            // accumulate

    add     x1, x1, #18            // sizeof(olm_block_q4_0)
    add     x2, x2, #34            // sizeof(olm_block_q8_0)
    sub     x3, x3, #1
    cbnz    x3, .Lloop

.Ldone:
    ret
