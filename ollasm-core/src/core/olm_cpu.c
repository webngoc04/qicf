#include "olm_cpu.h"
#include "ollasm-tensor.h"

#if defined(__x86_64__) || defined(__i386__) || defined(_M_AMD64) || defined(_M_IX86)
#include <cpuid.h>
#endif

enum olm_cpu_arch olm_cpu_arch(void) {
#if defined(__x86_64__) || defined(__amd64__) || defined(_M_AMD64)
    return OLM_CPU_X86_64;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return OLM_CPU_ARM64;
#elif defined(__riscv)
    return OLM_CPU_RISCV;
#else
    return OLM_CPU_UNKNOWN;
#endif
}

unsigned int olm_cpu_features(void) {
    unsigned int features = OLM_CPU_FEAT_NONE;

#if defined(__x86_64__) || defined(__i386__)
    unsigned int eax, ebx, ecx, edx;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        if (ecx & bit_F16C)   features |= OLM_CPU_FEAT_F16C;
        if (ecx & bit_AVX) {
            // Check for OSXSAVE and AVX2
            unsigned int exx, ebx2, ecx2, edx2;
            if (__get_cpuid_count(7, 0, &exx, &ebx2, &ecx2, &edx2)) {
                if (ebx2 & bit_AVX2) features |= OLM_CPU_FEAT_AVX2;
                if (ebx2 & bit_AVX512F) features |= OLM_CPU_FEAT_AVX512;
            }
        }
    }
#elif defined(__aarch64__) || defined(__ARM_NEON)
    features |= OLM_CPU_FEAT_NEON;
#if defined(__ARM_FEATURE_DOTPROD)
    features |= OLM_CPU_FEAT_DOTPROD;
#endif
#elif defined(__riscv_v) || defined(__riscv_vector)
    features |= OLM_CPU_FEAT_RVV;
#endif

    return features;
}

const char *olm_cpu_name(void) {
    switch (olm_cpu_arch()) {
        case OLM_CPU_X86_64: return "x86-64";
        case OLM_CPU_ARM64:  return "AArch64";
        case OLM_CPU_RISCV:  return "RISC-V";
        default:             return "unknown";
    }
}

void olm_init_cpu(void) {
    unsigned int feat = olm_cpu_features();

#if defined(__x86_64__)
    if (feat & OLM_CPU_FEAT_AVX2) {
        // Declare external assembly functions
        extern float vec_dot_q4_0_q8_0_avx2(int n, const void *x, const void *y);
        extern void matmul_avx2(float *dst, const float *a, const float *b, int m, int n, int k);

        // Set function pointers for dispatch
        olm_vec_dot_q4_0_q8_0_fn = vec_dot_q4_0_q8_0_avx2;
        olm_matmul_fn = matmul_avx2;
    }
#elif defined(__aarch64__)
    if (feat & OLM_CPU_FEAT_NEON) {
        extern float vec_dot_q4_0_q8_0_neon(int n, const void *x, const void *y);
        extern void matmul_neon(float *dst, const float *a, const float *b, int m, int n, int k);

        olm_vec_dot_q4_0_q8_0_fn = vec_dot_q4_0_q8_0_neon;
        olm_matmul_fn = matmul_neon;
    }
#elif defined(__riscv)
    if (feat & OLM_CPU_FEAT_RVV) {
        extern float vec_dot_q4_0_q8_0_rvv(int n, const void *x, const void *y);
        extern void matmul_rvv(float *dst, const float *a, const float *b, int m, int n, int k);

        olm_vec_dot_q4_0_q8_0_fn = vec_dot_q4_0_q8_0_rvv;
        olm_matmul_fn = matmul_rvv;
    }
#endif
}
