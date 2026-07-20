use std::time::Instant;

#[derive(Debug, Clone, serde::Serialize)]
pub struct BenchmarkResult {
    pub kernel: String,
    pub arch: String,
    pub gflops: f64,
    pub bandwidth_gbs: f64,
    pub time_us: f64,
}

pub fn cpu_benchmark() -> Vec<BenchmarkResult> {
    let mut results = Vec::new();

    // C-based cycle-accurate benchmark
    results.push(crate::c_bench_cpu());

    // Rust-based benchmark with Instant
    let m = 512u64;
    let n = 512u64;
    let k = 512u64;
    let a_size = (m * k) as usize;
    let b_size = (n * k) as usize;
    let c_size = (m * n) as usize;

    let mut a = vec![0.0f32; a_size];
    let mut b = vec![0.0f32; b_size];
    let mut c = vec![0.0f32; c_size];
    for i in 0..a_size { a[i] = (i as f32) * 0.01; }
    for i in 0..b_size { b[i] = (i as f32) * 0.01; }

    let start = Instant::now();
    unsafe {
        naive_sgemm(
            m as i32, n as i32, k as i32,
            a.as_ptr(), b.as_ptr(), c.as_mut_ptr(),
        );
    }
    let elapsed = start.elapsed();
    let time_s = elapsed.as_secs_f64();
    let ops = 2.0 * m as f64 * n as f64 * k as f64;
    let gflops = if time_s > 0.0 { ops / time_s / 1e9 } else { 0.0 };
    let bw = (a_size + b_size + c_size) as f64 * 4.0 / time_s / 1e9;

    results.push(BenchmarkResult {
        kernel: "sgemm_naive_rust".into(),
        arch: std::env::consts::ARCH.into(),
        gflops,
        bandwidth_gbs: bw,
        time_us: elapsed.as_micros() as f64,
    });

    results
}

pub fn gpu_benchmark() -> Vec<BenchmarkResult> {
    let mut results = Vec::new();

    match crate::QicfVkContext::new() {
        Some(vk) => {
            let ray_support = vk.is_ray_query_supported();
            results.push(BenchmarkResult {
                kernel: "vulkan_init_ray_query".into(),
                arch: if ray_support { "vulkan_rt".to_string() } else { "vulkan".to_string() },
                gflops: 0.0,
                bandwidth_gbs: 0.0,
                time_us: 0.0,
            });
            // Note: actual GPU compute benchmark requires SPIR-V shader loading
            // and pipeline creation. This is a placeholder that confirms Vulkan device init works.
        }
        None => {
            results.push(BenchmarkResult {
                kernel: "vulkan_unavailable".into(),
                arch: "vulkan".into(),
                gflops: 0.0,
                bandwidth_gbs: 0.0,
                time_us: 0.0,
            });
        }
    }

    results
}

pub fn memory_benchmark() -> Vec<BenchmarkResult> {
    let mut results = Vec::new();

    // C-based cycle-accurate benchmark
    results.push(crate::c_bench_memory());

    // Rust-based benchmark
    let size = 64 * 1024 * 1024;
    let mut buf = vec![0u8; size];
    for i in 0..buf.len() { buf[i] = (i & 0xFF) as u8; }

    let start = Instant::now();
    let mut sum: u8 = 0;
    for _ in 0..10 {
        for &b in buf.iter() { sum = sum.wrapping_add(b); }
    }
    let elapsed = start.elapsed();
    let time_s = elapsed.as_secs_f64();
    let bw = if time_s > 0.0 { (size as f64 * 10.0) / time_s / 1e9 } else { 0.0 };
    std::hint::black_box(sum);

    results.push(BenchmarkResult {
        kernel: "mem_read_seq_rust".into(),
        arch: std::env::consts::ARCH.into(),
        gflops: 0.0,
        bandwidth_gbs: bw,
        time_us: elapsed.as_micros() as f64,
    });

    results
}

unsafe fn naive_sgemm(m: i32, n: i32, k: i32, a: *const f32, b: *const f32, c: *mut f32) {
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for l in 0..k {
                let a_idx = (i * k + l) as isize;
                let b_idx = (j * k + l) as isize;
                sum += *a.offset(a_idx) * *b.offset(b_idx);
            }
            *c.offset((i * n + j) as isize) = sum;
        }
    }
}
