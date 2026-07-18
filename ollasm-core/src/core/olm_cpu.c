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
        if (edx & bit_SSE)    features |= OLM_CPU_FEAT_SSE;
        if (edx & bit_SSE2)   features |= OLM_CPU_FEAT_SSE2;
        if (ecx & bit_SSE4_1) features |= OLM_CPU_FEAT_SSE4_1;
        if (ecx & bit_F16C)   features |= OLM_CPU_FEAT_F16C;
        if (ecx & bit_AVX)    features |= OLM_CPU_FEAT_AVX;
        if (ecx & bit_FMA)    features |= OLM_CPU_FEAT_FMA3;

        if (ecx & bit_AVX) {
            unsigned int exx, ebx2, ecx2, edx2;
            if (__get_cpuid_count(7, 0, &exx, &ebx2, &ecx2, &edx2)) {
                if (ebx2 & bit_AVX2)    features |= OLM_CPU_FEAT_AVX2;
                if (ebx2 & bit_AVX512F) features |= OLM_CPU_FEAT_AVX512;
            }
        }
    }
    // Check for AMD FMA4 (requires separate CPUID leaf 0x80000001)
    unsigned int ext_ebx, ext_ecx, ext_edx;
    if (__get_cpuid(0x80000001, &eax, &ext_ebx, &ext_ecx, &ext_edx)) {
        if (ext_ecx & (1 << 16)) features |= OLM_CPU_FEAT_FMA4;
    }
#elif defined(__aarch64__) || defined(__ARM_NEON)
    features |= OLM_CPU_FEAT_NEON;
#if defined(__ARM_FEATURE_DOTPROD)
    features |= OLM_CPU_FEAT_NEON_DOTPROD;
#endif
#if defined(__ARM_FEATURE_SVE)
    features |= OLM_CPU_FEAT_SVE;
#endif
#if defined(__ARM_FEATURE_SVE2)
    features |= OLM_CPU_FEAT_SVE2;
#endif
#elif defined(__riscv_v) || defined(__riscv_vector)
    features |= OLM_CPU_FEAT_RVV;
    unsigned long vlenb;
    asm("csrr %0, vlenb" : "=r"(vlenb));
    if (vlenb >= 64)  features |= OLM_CPU_FEAT_RVV_M4;
    if (vlenb >= 128) features |= OLM_CPU_FEAT_RVV_M8;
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

// x86 matmul dispatch prototypes
extern void matmul_sse(float *dst, const float *a, const float *b, int m, int n, int k);
extern void matmul_avx(float *dst, const float *a, const float *b, int m, int n, int k);
extern void matmul_avx2(float *dst, const float *a, const float *b, int m, int n, int k);
extern void matmul_fma4(float *dst, const float *a, const float *b, int m, int n, int k);
extern void matmul_avx512(float *dst, const float *a, const float *b, int m, int n, int k);
extern void matmul_avx2_fma_16x6(float *dst, const float *a, const float *b, int m, int n, int k);

// x86 dot product dispatch prototypes
extern float vec_dot_q4_0_q8_0_sse(int n, const void *x, const void *y);
extern float vec_dot_q4_0_q8_0_avx2(int n, const void *x, const void *y);
extern float vec_dot_q4_0_q8_0_avx512(int n, const void *x, const void *y);

// ARM dispatch prototypes
extern void matmul_neon(float *dst, const float *a, const float *b, int m, int n, int k);
extern void matmul_neon_dotprod(float *dst, const float *a, const float *b, int m, int n, int k);
extern void matmul_sve(float *dst, const float *a, const float *b, int m, int n, int k);
extern void matmul_sve2(float *dst, const float *a, const float *b, int m, int n, int k);
extern void matmul_q4_0_neon(float *dst, const void *a_q4, const void *b_q8, int m, int n, int k);
extern float vec_dot_q4_0_q8_0_neon(int n, const void *x, const void *y);
extern float vec_dot_q4_0_q8_0_neon_dotprod(int n, const void *x, const void *y);
extern float vec_dot_q4_0_q8_0_sve(int n, const void *x, const void *y);

// RISC-V dispatch prototypes
extern void matmul_rvv(float *dst, const float *a, const float *b, int m, int n, int k);
extern void matmul_rvv_m4(float *dst, const float *a, const float *b, int m, int n, int k);
extern void matmul_rvv_m8(float *dst, const float *a, const float *b, int m, int n, int k);
extern void matmul_rvv_seg(float *dst, const float *a, const float *b, int m, int n, int k);
extern float vec_dot_q4_0_q8_0_rvv(int n, const void *x, const void *y);
extern float vec_dot_q4_0_q8_0_rvv_m4(int n, const void *x, const void *y);
extern float vec_dot_q4_0_q8_0_rvv_m8(int n, const void *x, const void *y);

struct x86_matmul_option {
    unsigned int required_mask;
    void (*fn)(float *, const float *, const float *, int, int, int);
};

struct x86_dot_option {
    unsigned int required_mask;
    float (*fn)(int, const void *, const void *);
};

static void olm_init_x86(unsigned int feat) {
    static const struct x86_matmul_option matmul_opts[] = {
        { OLM_CPU_FEAT_AVX512, matmul_avx512 },
        { OLM_CPU_FEAT_AVX2 | OLM_CPU_FEAT_FMA3, matmul_avx2_fma_16x6 },
        { OLM_CPU_FEAT_AVX2, matmul_avx2 },
        { OLM_CPU_FEAT_AVX, matmul_avx },
        { OLM_CPU_FEAT_FMA4, matmul_fma4 },
        { OLM_CPU_FEAT_SSE, matmul_sse },
    };

    static const struct x86_dot_option dot_opts[] = {
        { OLM_CPU_FEAT_AVX512, vec_dot_q4_0_q8_0_avx512 },
        { OLM_CPU_FEAT_AVX2, vec_dot_q4_0_q8_0_avx2 },
        { OLM_CPU_FEAT_SSE4_1, vec_dot_q4_0_q8_0_sse },
    };

    // Match best matmul
    for (size_t i = 0; i < sizeof(matmul_opts) / sizeof(matmul_opts[0]); i++) {
        if ((feat & matmul_opts[i].required_mask) == matmul_opts[i].required_mask) {
            olm_matmul_fn = matmul_opts[i].fn;
            break;
        }
    }

    // Match best dot product
    for (size_t i = 0; i < sizeof(dot_opts) / sizeof(dot_opts[0]); i++) {
        if ((feat & dot_opts[i].required_mask) == dot_opts[i].required_mask) {
            olm_vec_dot_q4_0_q8_0_fn = dot_opts[i].fn;
            break;
        }
    }
}


struct arm_matmul_option {
    unsigned int required_mask;
    void (*fn)(float *, const float *, const float *, int, int, int);
};

struct arm_dot_option {
    unsigned int required_mask;
    float (*fn)(int, const void *, const void *);
};

static void olm_init_arm(unsigned int feat) {
    static const struct arm_matmul_option matmul_opts[] = {
        { OLM_CPU_FEAT_SVE2, matmul_sve2 },
        { OLM_CPU_FEAT_SVE, matmul_sve },
        { OLM_CPU_FEAT_NEON_DOTPROD, matmul_neon_dotprod },
        { OLM_CPU_FEAT_NEON, matmul_neon },
    };

    static const struct arm_dot_option dot_opts[] = {
        { OLM_CPU_FEAT_SVE, vec_dot_q4_0_q8_0_sve },
        { OLM_CPU_FEAT_NEON_DOTPROD, vec_dot_q4_0_q8_0_neon_dotprod },
        { OLM_CPU_FEAT_NEON, vec_dot_q4_0_q8_0_neon },
    };

    // Match best matmul
    for (size_t i = 0; i < sizeof(matmul_opts) / sizeof(matmul_opts[0]); i++) {
        if ((feat & matmul_opts[i].required_mask) == matmul_opts[i].required_mask) {
            olm_matmul_fn = matmul_opts[i].fn;
            break;
        }
    }

    // Match best dot product
    for (size_t i = 0; i < sizeof(dot_opts) / sizeof(dot_opts[0]); i++) {
        if ((feat & dot_opts[i].required_mask) == dot_opts[i].required_mask) {
            olm_vec_dot_q4_0_q8_0_fn = dot_opts[i].fn;
            break;
        }
    }
}

struct riscv_matmul_option {
    unsigned int required_mask;
    void (*fn)(float *, const float *, const float *, int, int, int);
};

struct riscv_dot_option {
    unsigned int required_mask;
    float (*fn)(int, const void *, const void *);
};

static void olm_init_riscv(unsigned int feat) {
    static const struct riscv_matmul_option matmul_opts[] = {
        { OLM_CPU_FEAT_RVV_M8, matmul_rvv_m8 },
        { OLM_CPU_FEAT_RVV_M4, matmul_rvv_m4 },
        { OLM_CPU_FEAT_RVV, matmul_rvv_seg },
    };

    static const struct riscv_dot_option dot_opts[] = {
        { OLM_CPU_FEAT_RVV_M8, vec_dot_q4_0_q8_0_rvv_m8 },
        { OLM_CPU_FEAT_RVV_M4, vec_dot_q4_0_q8_0_rvv_m4 },
        { OLM_CPU_FEAT_RVV, vec_dot_q4_0_q8_0_rvv },
    };

    // Match best matmul
    for (size_t i = 0; i < sizeof(matmul_opts) / sizeof(matmul_opts[0]); i++) {
        if ((feat & matmul_opts[i].required_mask) == matmul_opts[i].required_mask) {
            olm_matmul_fn = matmul_opts[i].fn;
            break;
        }
    }

    // Match best dot product
    for (size_t i = 0; i < sizeof(dot_opts) / sizeof(dot_opts[0]); i++) {
        if ((feat & dot_opts[i].required_mask) == dot_opts[i].required_mask) {
            olm_vec_dot_q4_0_q8_0_fn = dot_opts[i].fn;
            break;
        }
    }
}


void olm_init_cpu(void) {
    unsigned int feat = olm_cpu_features();

    switch (olm_cpu_arch()) {
        case OLM_CPU_X86_64:
            olm_init_x86(feat);
            break;
        case OLM_CPU_ARM64:
            olm_init_arm(feat);
            break;
        case OLM_CPU_RISCV:
            olm_init_riscv(feat);
            break;
        default:
            break;
    }
}
