#ifndef OLLASM_SAMPLER_H
#define OLLASM_SAMPLER_H

#include <stdint.h>
#include <stdbool.h>

#define OLM_SAMPLER_MAX_LOGIT_BIAS 1024
#define OLM_SAMPLER_MAX_CANDIDATES 131072

struct olm_sampler_ctx;

enum olm_sampler_type {
    OLM_SAMPLER_GREEDY       = 0,
    OLM_SAMPLER_DIST         = 1,
    OLM_SAMPLER_TOP_K        = 2,
    OLM_SAMPLER_TOP_P        = 3,
    OLM_SAMPLER_MIN_P        = 4,
    OLM_SAMPLER_TYPICAL      = 5,
    OLM_SAMPLER_TEMPERATURE  = 6,
    OLM_SAMPLER_MIROSTAT_V1  = 7,
    OLM_SAMPLER_MIROSTAT_V2  = 8,
    OLM_SAMPLER_XTC          = 9,
    OLM_SAMPLER_DRY          = 10,
    OLM_SAMPLER_ADAPTIVE_P   = 11,
    OLM_SAMPLER_PENALTIES    = 12,
    OLM_SAMPLER_LOGIT_BIAS   = 13,
    OLM_SAMPLER_INFILL       = 14,
    OLM_SAMPLER_TOP_N_SIGMA  = 15,
    OLM_SAMPLER_COUNT
};

struct olm_sampler_candidate {
    int32_t token;
    float   logit;
    float   prob;
};

struct olm_sampler_config {
    float temperature;
    int   top_k;
    float top_p;
    float min_p;
    float typical_p;
    float xtc_probability;
    float xtc_threshold;
    float mirostat_tau;
    float mirostat_eta;
    int   mirostat_m;
    float dry_multiplier;
    float dry_base;
    int   dry_allowed_length;
    int   dry_penalty_last_n;
    float presence_penalty;
    float frequency_penalty;
    float repeat_penalty;
    int   repeat_last_n;
    float penalty_prompt_tokens;
    int   penalty_prompt_n;
};

struct olm_sampler_ctx *olm_sampler_init(void);
void olm_sampler_free(struct olm_sampler_ctx *ctx);

void olm_sampler_set_config(struct olm_sampler_ctx *ctx, const struct olm_sampler_config *cfg);
void olm_sampler_apply(struct olm_sampler_ctx *ctx, float *logits, int n_logits, int32_t *tokens, int n_tokens, int *output, int n_output);

void olm_sampler_apply_temperature(float *logits, int n, float temp);
void olm_sampler_apply_top_k(float *logits, int n, int k);
void olm_sampler_apply_top_p(float *probs, int n, float p);
void olm_sampler_apply_min_p(float *probs, int n, float p);
void olm_sampler_apply_typical(float *probs, int n, float p);
void olm_sampler_softmax(float *logits, int n);
void olm_sampler_renormalize(float *probs, int n);
int  olm_sampler_sample(float *probs, int n, uint64_t *seed);
int  olm_sampler_sample_greedy(const float *logits, int n);

void olm_sampler_apply_repetition_penalty(float *logits, int n, const int32_t *prev, int n_prev, float penalty);
void olm_sampler_apply_frequency_penalty(float *logits, int n, const int32_t *prev, int n_prev, float penalty);
void olm_sampler_apply_presence_penalty(float *logits, int n, const int32_t *prev, int n_prev, float penalty);

struct olm_logit_bias {
    int32_t token;
    float   bias;
};

void olm_sampler_apply_logit_bias(float *logits, int n, const struct olm_logit_bias *biases, int n_biases);

#endif
