fn main() {
    tonic_build::compile_protos("proto/ollasm.proto").unwrap_or(());
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let core_dir = root.join("../core");
    let kern_dir = root.join("../kernels");

    let c_sources = [
        "ollasm-quants.c", "ollasm-format.c", "ollasm-tensor.c",
        "olm_cpu.c", "qicf-format.c", "qicf-exec.c",
        "qicf-converter.c", "qicf-vk.c", "qicf-cow.c",
        "ollasm-bench.c",
        "ollasm-vocab.c", "ollasm-sampler.c",
        "ollasm-grammar.c", "ollasm-batch.c",
        "ollasm-model.c",
    ];

    // Link math library and Vulkan runtime
    println!("cargo:rustc-link-lib=m");
    println!("cargo:rustc-link-lib=vulkan");

    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    let mut build = cc::Build::new();
    for src in &c_sources {
        build.file(core_dir.join(src));
    }
    build.include(&core_dir);
    if target_arch == "x86_64" {
        build.include(kern_dir.join("asm/x86"));
    } else if target_arch == "aarch64" {
        build.include(kern_dir.join("asm/arm"));
    } else if target_arch.starts_with("riscv") {
        build.include(kern_dir.join("asm/riscv"));
    }
    for src in &c_sources {
        println!("cargo:rerun-if-changed={}", core_dir.join(src).display());
    }
    println!("cargo:rerun-if-changed={}", root.join("proto/ollasm.proto").display());

    // Track all assembly files
    let asm_dirs = [
        kern_dir.join("asm/x86"),
        kern_dir.join("asm/arm"),
        kern_dir.join("asm/riscv"),
    ];
    for dir in &asm_dirs {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().map_or(false, |e| e == "S") {
                    println!("cargo:rerun-if-changed={}", path.display());
                }
            }
        }
    }

    build.flag("-O3");
    build.compile("ollasm_core_c");

    if target_arch == "x86_64" {
        // Build all x86 assembly variants with appropriate flags
        let x86_dir = kern_dir.join("asm/x86");

        // SSE baseline
        cc::Build::new()
            .file(x86_dir.join("matmul_sse.S"))
            .flag("-msse2").flag("-mf16c")
            .compile("ollasm_asm_sse");

        // AVX (no FMA)
        cc::Build::new()
            .file(x86_dir.join("matmul_avx.S"))
            .flag("-mavx").flag("-mf16c")
            .compile("ollasm_asm_avx");

        // FMA4 (AMD)
        cc::Build::new()
            .file(x86_dir.join("matmul_fma4.S"))
            .flag("-mavx").flag("-mfma4")
            .compile("ollasm_asm_fma4");

        // AVX2 + FMA3
        cc::Build::new()
            .file(x86_dir.join("matmul_avx2.S"))
            .file(x86_dir.join("matmul_avx2_fma_16x6.S"))
            .file(x86_dir.join("dot_q4_0.S"))
            .flag("-mavx2").flag("-mf16c").flag("-mfma")
            .compile("ollasm_asm_avx2");

        // AVX-512
        cc::Build::new()
            .file(x86_dir.join("matmul_avx512.S"))
            .file(x86_dir.join("dot_q4_0_avx512.S"))
            .flag("-mavx512f").flag("-mavx512cd").flag("-mavx512bw").flag("-mf16c")
            .compile("ollasm_asm_avx512");

        // SSE4.1 dot product
        cc::Build::new()
            .file(x86_dir.join("dot_q4_0_sse.S"))
            .flag("-msse4.1")
            .compile("ollasm_asm_sse_dot");
    } else if target_arch == "aarch64" {
        // Build ARM assembly variants
        let arm_dir = kern_dir.join("asm/arm");
        cc::Build::new()
            .files(vec![
                arm_dir.join("matmul_neon.S"),
                arm_dir.join("dot_q4_0.S"),
            ])
            .compile("ollasm_asm_neon");

        cc::Build::new()
            .files(vec![
                arm_dir.join("matmul_neon_dotprod.S"),
                arm_dir.join("dot_q4_0_neon_dotprod.S"),
            ])
            .flag("-march=armv8.2-a+dotprod")
            .compile("ollasm_asm_neon_dotprod");

        cc::Build::new()
            .files(vec![
                arm_dir.join("matmul_sve.S"),
                arm_dir.join("dot_q4_0_sve.S"),
            ])
            .flag("-march=armv8.2-a+sve")
            .compile("ollasm_asm_sve");

        cc::Build::new()
            .file(arm_dir.join("matmul_sve2.S"))
            .flag("-march=armv8.2-a+sve2")
            .compile("ollasm_asm_sve2");

        cc::Build::new()
            .file(arm_dir.join("matmul_q4_0_neon.S"))
            .flag("-march=armv8.2-a+dotprod")
            .compile("ollasm_asm_q4_neon");
    } else if target_arch.starts_with("riscv") {
        // Build RISC-V assembly variants
        let rv_dir = kern_dir.join("asm/riscv");
        cc::Build::new()
            .file(rv_dir.join("matmul_rvv.S"))
            .file(rv_dir.join("dot_q4_0.S"))
            .flag("-march=rv64gcv")
            .compile("ollasm_asm_rvv");

        cc::Build::new()
            .files(vec![
                rv_dir.join("matmul_rvv_m4.S"),
                rv_dir.join("dot_q4_0_rvv_m4.S"),
            ])
            .flag("-march=rv64gcv")
            .compile("ollasm_asm_rvv_m4");

        cc::Build::new()
            .files(vec![
                rv_dir.join("matmul_rvv_m8.S"),
                rv_dir.join("dot_q4_0_rvv_m8.S"),
            ])
            .flag("-march=rv64gcv")
            .compile("ollasm_asm_rvv_m8");

        cc::Build::new()
            .file(rv_dir.join("matmul_rvv_seg.S"))
            .flag("-march=rv64gcv")
            .compile("ollasm_asm_rvv_seg");
    }
}
