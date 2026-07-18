#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdio.h>

#if defined(__x86_64__)
static inline uint64_t bench_cycles(void) {
    uint32_t lo, hi;
    __asm__ volatile("rdtscp" : "=a"(lo), "=d"(hi) :: "ecx");
    return ((uint64_t)hi << 32) | lo;
}
#elif defined(__aarch64__)
static inline uint64_t bench_cycles(void) {
    uint64_t cnt;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(cnt));
    return cnt;
}
#elif defined(__riscv)
static inline uint64_t bench_cycles(void) {
    uint64_t cnt;
    __asm__ volatile("csrr %0, cycle" : "=r"(cnt));
    return cnt;
}
#else
static inline uint64_t bench_cycles(void) {
    return 0;
}
#endif

#define BENCH_ITER 100

typedef struct {
    double gflops;
    double bandwidth_gbs;
    double time_us;
} bench_result;

static bench_result bench_sgemm(int m, int n, int k,
                                 const float *a, const float *b, float *c) {
    uint64_t start = bench_cycles();
    for (int iter = 0; iter < BENCH_ITER; iter++) {
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                float sum = 0.0f;
                for (int l = 0; l < k; l++) {
                    sum += a[i * k + l] * b[j * k + l];
                }
                c[i * n + j] = sum;
            }
        }
    }
    uint64_t end = bench_cycles();
    uint64_t cycles = (end - start) / BENCH_ITER;

    double time_s = (double)cycles / 2.4e9; // assume 2.4 GHz for cycle->sec
    double ops = 2.0 * m * n * k;
    bench_result r;
    r.gflops = ops / time_s / 1e9;
    r.bandwidth_gbs = (double)(m * k + n * k + m * n) * 4.0 / time_s / 1e9;
    r.time_us = time_s * 1e6;
    return r;
}

bench_result ollasm_bench_cpu(void) {
    int m = 512, n = 512, k = 512;
    float a[512 * 512], b[512 * 512], c[512 * 512];
    for (int i = 0; i < m * k; i++) a[i] = (float)i * 0.01f;
    for (int i = 0; i < n * k; i++) b[i] = (float)i * 0.01f;
    memset(c, 0, sizeof(c));
    return bench_sgemm(m, n, k, a, b, c);
}

bench_result ollasm_bench_memory(void) {
    size_t size = 64 * 1024 * 1024;
    static char buf[64 * 1024 * 1024];
    for (size_t i = 0; i < size; i++) buf[i] = (char)(i & 0xFF);

    uint64_t start = bench_cycles();
    volatile char sum = 0;
    for (int iter = 0; iter < 10; iter++) {
        for (size_t i = 0; i < size; i++) {
            sum += buf[i];
        }
    }
    uint64_t end = bench_cycles();
    (void)sum;

    double time_s = (double)(end - start) / 2.4e9;
    bench_result r;
    r.gflops = 0;
    r.bandwidth_gbs = (double)size * 10.0 / time_s / 1e9;
    r.time_us = time_s * 1e6;
    return r;
}
