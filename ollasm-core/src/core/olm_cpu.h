#ifndef OLM_CPU_H
#define OLM_CPU_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

enum olm_cpu_arch {
    OLM_CPU_UNKNOWN = 0,
    OLM_CPU_X86_64  = 1,
    OLM_CPU_ARM64   = 2,
    OLM_CPU_RISCV   = 3,
};

enum olm_cpu_features {
    OLM_CPU_FEAT_NONE       = 0,
    OLM_CPU_FEAT_SSE        = 1 << 0,
    OLM_CPU_FEAT_SSE2       = 1 << 1,
    OLM_CPU_FEAT_SSE4_1     = 1 << 2,
    OLM_CPU_FEAT_AVX        = 1 << 3,
    OLM_CPU_FEAT_AVX2       = 1 << 4,
    OLM_CPU_FEAT_AVX512     = 1 << 5,
    OLM_CPU_FEAT_F16C       = 1 << 6,
    OLM_CPU_FEAT_FMA3       = 1 << 7,
    OLM_CPU_FEAT_FMA4       = 1 << 8,
    OLM_CPU_FEAT_NEON       = 1 << 9,
    OLM_CPU_FEAT_NEON_DOTPROD = 1 << 10,
    OLM_CPU_FEAT_SVE        = 1 << 11,
    OLM_CPU_FEAT_SVE2       = 1 << 12,
    OLM_CPU_FEAT_RVV        = 1 << 13,
    OLM_CPU_FEAT_RVV_M4     = 1 << 14,
    OLM_CPU_FEAT_RVV_M8     = 1 << 15,
};

enum olm_cpu_arch olm_cpu_arch(void);
unsigned int olm_cpu_features(void);
const char *olm_cpu_name(void);
void olm_init_cpu(void);

#ifdef __cplusplus
}
#endif

#endif
