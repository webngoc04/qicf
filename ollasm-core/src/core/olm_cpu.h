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
    OLM_CPU_FEAT_NONE     = 0,
    OLM_CPU_FEAT_AVX2     = 1 << 0,
    OLM_CPU_FEAT_AVX512   = 1 << 1,
    OLM_CPU_FEAT_F16C     = 1 << 2,
    OLM_CPU_FEAT_NEON     = 1 << 3,
    OLM_CPU_FEAT_RVV      = 1 << 4,
    OLM_CPU_FEAT_DOTPROD  = 1 << 5,  // ARM dot-product
};

enum olm_cpu_arch olm_cpu_arch(void);
unsigned int olm_cpu_features(void);
const char *olm_cpu_name(void);
void olm_init_cpu(void);

#ifdef __cplusplus
}
#endif

#endif
