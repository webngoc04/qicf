#include "ollasm-sampler.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

struct olm_sampler_ctx {
    struct olm_sampler_config config;
    struct olm_sampler_candidate *candidates;
    int candidates_cap;
    float mirostat_miu;
    uint64_t seed;
};

typedef struct {
    float val;
    int idx;
} val_idx_pair;

typedef struct {
    float prob;
    int idx;
    double delta;
} typical_entry;

static uint64_t xorshift64(uint64_t *seed) {
    uint64_t x = *seed;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *seed = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static double uniform01(uint64_t *seed) {
    return (double)xorshift64(seed) / 1.8446744073709552e19;
}

static int cmp_candidate_logit_desc(const void *a, const void *b) {
    float fa = ((const struct olm_sampler_candidate *)a)->logit;
    float fb = ((const struct olm_sampler_candidate *)b)->logit;
    if (fa > fb) return -1;
    if (fa < fb) return 1;
    return 0;
}

static int cmp_candidate_prob_desc(const void *a, const void *b) {
    float fa = ((const struct olm_sampler_candidate *)a)->prob;
    float fb = ((const struct olm_sampler_candidate *)b)->prob;
    if (fa > fb) return -1;
    if (fa < fb) return 1;
    return 0;
}

static int cmp_val_idx_desc(const void *a, const void *b) {
    float fa = ((const val_idx_pair *)a)->val;
    float fb = ((const val_idx_pair *)b)->val;
    if (fa > fb) return -1;
    if (fa < fb) return 1;
    return 0;
}

static int cmp_typical_delta(const void *a, const void *b) {
    double da = ((const typical_entry *)a)->delta;
    double db = ((const typical_entry *)b)->delta;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

static int get_prev_token(const int32_t *tokens, int n_tokens, const int *output, int pos) {
    if (pos < n_tokens) return tokens[pos];
    return output[pos - n_tokens];
}

struct olm_sampler_ctx *olm_sampler_init(void) {
    struct olm_sampler_ctx *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->candidates = malloc(sizeof(struct olm_sampler_candidate) * OLM_SAMPLER_MAX_CANDIDATES);
    if (!ctx->candidates) {
        free(ctx);
        return NULL;
    }
    ctx->candidates_cap = OLM_SAMPLER_MAX_CANDIDATES;
    ctx->mirostat_miu = 0.0f;
    ctx->seed = 1;
    return ctx;
}

void olm_sampler_free(struct olm_sampler_ctx *ctx) {
    if (!ctx) return;
    free(ctx->candidates);
    free(ctx);
}

void olm_sampler_set_config(struct olm_sampler_ctx *ctx, const struct olm_sampler_config *cfg) {
    memcpy(&ctx->config, cfg, sizeof(ctx->config));
}

void olm_sampler_apply_temperature(float *logits, int n, float temp) {
    if (temp <= 0.0f) {
        int max_i = 0;
        for (int i = 1; i < n; i++) {
            if (logits[i] > logits[max_i]) max_i = i;
        }
        for (int i = 0; i < n; i++) {
            logits[i] = -INFINITY;
        }
        logits[max_i] = 0.0f;
        return;
    }
    double inv_temp = 1.0 / temp;
    for (int i = 0; i < n; i++) {
        logits[i] = (float)(logits[i] * inv_temp);
    }
}

void olm_sampler_apply_top_k(float *logits, int n, int k) {
    if (k <= 0 || k >= n) return;
    val_idx_pair *pairs = malloc(n * sizeof(val_idx_pair));
    if (!pairs) return;
    for (int i = 0; i < n; i++) {
        pairs[i].val = logits[i];
        pairs[i].idx = i;
    }
    qsort(pairs, n, sizeof(val_idx_pair), cmp_val_idx_desc);
    for (int i = k; i < n; i++) {
        logits[pairs[i].idx] = -INFINITY;
    }
    free(pairs);
}

void olm_sampler_apply_top_p(float *probs, int n, float p) {
    if (p <= 0.0f || p >= 1.0f) return;
    val_idx_pair *pairs = malloc(n * sizeof(val_idx_pair));
    if (!pairs) return;
    for (int i = 0; i < n; i++) {
        pairs[i].val = probs[i];
        pairs[i].idx = i;
    }
    qsort(pairs, n, sizeof(val_idx_pair), cmp_val_idx_desc);
    double cumsum = 0.0;
    int cutoff = n;
    for (int i = 0; i < n; i++) {
        cumsum += pairs[i].val;
        if (cumsum >= p) {
            cutoff = i + 1;
            break;
        }
    }
    for (int i = cutoff; i < n; i++) {
        probs[pairs[i].idx] = 0.0f;
    }
    free(pairs);
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += probs[i];
    }
    if (sum > 0.0) {
        double inv_sum = 1.0 / sum;
        for (int i = 0; i < n; i++) {
            probs[i] = (float)(probs[i] * inv_sum);
        }
    }
}

void olm_sampler_apply_min_p(float *probs, int n, float p) {
    if (p <= 0.0f) return;
    float max_prob = 0.0f;
    for (int i = 0; i < n; i++) {
        if (probs[i] > max_prob) max_prob = probs[i];
    }
    float threshold = p * max_prob;
    for (int i = 0; i < n; i++) {
        if (probs[i] < threshold) probs[i] = 0.0f;
    }
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += probs[i];
    }
    if (sum > 0.0) {
        double inv_sum = 1.0 / sum;
        for (int i = 0; i < n; i++) {
            probs[i] = (float)(probs[i] * inv_sum);
        }
    }
}

void olm_sampler_apply_typical(float *probs, int n, float p) {
    if (p <= 0.0f || p >= 1.0f) return;
    double entropy = 0.0;
    for (int i = 0; i < n; i++) {
        if (probs[i] > 0.0f) {
            entropy -= probs[i] * log(probs[i]);
        }
    }
    typical_entry *entries = malloc(n * sizeof(typical_entry));
    if (!entries) return;
    for (int i = 0; i < n; i++) {
        double s = probs[i] > 0.0f ? -log(probs[i]) : 100.0;
        entries[i].prob = probs[i];
        entries[i].idx = i;
        entries[i].delta = fabs(s - entropy);
    }
    qsort(entries, n, sizeof(typical_entry), cmp_typical_delta);
    double cumsum = 0.0;
    int cutoff = n;
    for (int i = 0; i < n; i++) {
        cumsum += entries[i].prob;
        if (cumsum >= p) {
            cutoff = i + 1;
            break;
        }
    }
    for (int i = 0; i < n; i++) {
        probs[i] = 0.0f;
    }
    for (int i = 0; i < cutoff; i++) {
        probs[entries[i].idx] = entries[i].prob;
    }
    free(entries);
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += probs[i];
    }
    if (sum > 0.0) {
        double inv_sum = 1.0 / sum;
        for (int i = 0; i < n; i++) {
            probs[i] = (float)(probs[i] * inv_sum);
        }
    }
}

void olm_sampler_softmax(float *logits, int n) {
    double max_val = -INFINITY;
    for (int i = 0; i < n; i++) {
        if ((double)logits[i] > max_val) max_val = (double)logits[i];
    }
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += exp((double)logits[i] - max_val);
    }
    if (sum == 0.0) sum = 1.0;
    double inv_sum = 1.0 / sum;
    for (int i = 0; i < n; i++) {
        logits[i] = (float)(exp((double)logits[i] - max_val) * inv_sum);
    }
}

void olm_sampler_renormalize(float *probs, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += probs[i];
    }
    if (sum > 0.0) {
        double inv_sum = 1.0 / sum;
        for (int i = 0; i < n; i++) {
            probs[i] = (float)(probs[i] * inv_sum);
        }
    }
}

int olm_sampler_sample(float *probs, int n, uint64_t *seed) {
    double r = uniform01(seed);
    double cumsum = 0.0;
    for (int i = 0; i < n; i++) {
        cumsum += probs[i];
        if (r < cumsum) return i;
    }
    return n - 1;
}

int olm_sampler_sample_greedy(const float *logits, int n) {
    int max_i = 0;
    for (int i = 1; i < n; i++) {
        if (logits[i] > logits[max_i]) max_i = i;
    }
    return max_i;
}

void olm_sampler_apply_repetition_penalty(float *logits, int n, const int32_t *prev, int n_prev, float penalty) {
    if (penalty == 1.0f || n_prev <= 0) return;
    for (int i = 0; i < n_prev; i++) {
        int t = prev[i];
        if (t < 0 || t >= n) continue;
        if (logits[t] > 0.0f) {
            logits[t] /= penalty;
        } else {
            logits[t] *= penalty;
        }
    }
}

void olm_sampler_apply_frequency_penalty(float *logits, int n, const int32_t *prev, int n_prev, float penalty) {
    if (penalty == 0.0f || n_prev <= 0) return;
    int *counts = calloc(n, sizeof(int));
    if (!counts) return;
    for (int i = 0; i < n_prev; i++) {
        int t = prev[i];
        if (t >= 0 && t < n) counts[t]++;
    }
    for (int i = 0; i < n; i++) {
        if (counts[i] > 0) logits[i] -= penalty * counts[i];
    }
    free(counts);
}

void olm_sampler_apply_presence_penalty(float *logits, int n, const int32_t *prev, int n_prev, float penalty) {
    if (penalty == 0.0f || n_prev <= 0) return;
    char *seen = calloc(n, 1);
    if (!seen) return;
    for (int i = 0; i < n_prev; i++) {
        int t = prev[i];
        if (t >= 0 && t < n) seen[t] = 1;
    }
    for (int i = 0; i < n; i++) {
        if (seen[i]) logits[i] -= penalty;
    }
    free(seen);
}

void olm_sampler_apply_logit_bias(float *logits, int n, const struct olm_logit_bias *biases, int n_biases) {
    for (int i = 0; i < n_biases; i++) {
        int t = biases[i].token;
        if (t >= 0 && t < n) logits[t] += biases[i].bias;
    }
}

void olm_sampler_apply(struct olm_sampler_ctx *ctx, float *logits, int n_logits, int32_t *tokens, int n_tokens, int *output, int n_output) {
    struct olm_sampler_config *cfg = &ctx->config;
    if (n_logits > ctx->candidates_cap) return;
    for (int o = 0; o < n_output; o++) {
        for (int i = 0; i < n_logits; i++) {
            ctx->candidates[i].token = i;
            ctx->candidates[i].logit = logits[i];
            ctx->candidates[i].prob = 0.0f;
        }
        int total_prev = n_tokens + o;
        if (cfg->repeat_penalty != 1.0f && total_prev > 0) {
            int start = total_prev > cfg->repeat_last_n ? total_prev - cfg->repeat_last_n : 0;
            float rp = cfg->repeat_penalty;
            for (int i = start; i < total_prev; i++) {
                int t = get_prev_token(tokens, n_tokens, output, i);
                if (t < 0 || t >= n_logits) continue;
                if (ctx->candidates[t].logit > 0.0f) {
                    ctx->candidates[t].logit /= rp;
                } else {
                    ctx->candidates[t].logit *= rp;
                }
            }
        }
        if (cfg->frequency_penalty != 0.0f && total_prev > 0) {
            int start = total_prev > cfg->repeat_last_n ? total_prev - cfg->repeat_last_n : 0;
            int *counts = calloc(n_logits, sizeof(int));
            if (counts) {
                for (int i = start; i < total_prev; i++) {
                    int t = get_prev_token(tokens, n_tokens, output, i);
                    if (t >= 0 && t < n_logits) counts[t]++;
                }
                for (int i = 0; i < n_logits; i++) {
                    if (counts[i] > 0) ctx->candidates[i].logit -= cfg->frequency_penalty * counts[i];
                }
                free(counts);
            }
        }
        if (cfg->presence_penalty != 0.0f && total_prev > 0) {
            int start = total_prev > cfg->repeat_last_n ? total_prev - cfg->repeat_last_n : 0;
            char *seen = calloc(n_logits, 1);
            if (seen) {
                for (int i = start; i < total_prev; i++) {
                    int t = get_prev_token(tokens, n_tokens, output, i);
                    if (t >= 0 && t < n_logits) seen[t] = 1;
                }
                for (int i = 0; i < n_logits; i++) {
                    if (seen[i]) ctx->candidates[i].logit -= cfg->presence_penalty;
                }
                free(seen);
            }
        }
        float temp = cfg->temperature;
        if (temp <= 0.0f) {
            int max_i = 0;
            for (int i = 1; i < n_logits; i++) {
                if (ctx->candidates[i].logit > ctx->candidates[max_i].logit) max_i = i;
            }
            output[o] = ctx->candidates[max_i].token;
            continue;
        }
        double inv_temp = 1.0 / temp;
        for (int i = 0; i < n_logits; i++) {
            ctx->candidates[i].logit = (float)(ctx->candidates[i].logit * inv_temp);
        }
        int top_k = cfg->top_k;
        if (top_k > 0 && top_k < n_logits) {
            qsort(ctx->candidates, n_logits, sizeof(struct olm_sampler_candidate), cmp_candidate_logit_desc);
            for (int i = top_k; i < n_logits; i++) {
                ctx->candidates[i].logit = -INFINITY;
            }
        }
        double max_val = -INFINITY;
        for (int i = 0; i < n_logits; i++) {
            if ((double)ctx->candidates[i].logit > max_val) max_val = (double)ctx->candidates[i].logit;
        }
        double softmax_sum = 0.0;
        for (int i = 0; i < n_logits; i++) {
            double e = exp((double)ctx->candidates[i].logit - max_val);
            ctx->candidates[i].prob = (float)e;
            softmax_sum += e;
        }
        if (softmax_sum > 0.0) {
            double inv_ss = 1.0 / softmax_sum;
            for (int i = 0; i < n_logits; i++) {
                ctx->candidates[i].prob = (float)(ctx->candidates[i].prob * inv_ss);
            }
        }
        float top_p = cfg->top_p;
        if (top_p > 0.0f && top_p < 1.0f) {
            qsort(ctx->candidates, n_logits, sizeof(struct olm_sampler_candidate), cmp_candidate_prob_desc);
            double cumsum = 0.0;
            int cutoff = n_logits;
            for (int i = 0; i < n_logits; i++) {
                cumsum += ctx->candidates[i].prob;
                if (cumsum >= top_p) {
                    cutoff = i + 1;
                    break;
                }
            }
            for (int i = cutoff; i < n_logits; i++) {
                ctx->candidates[i].prob = 0.0f;
            }
            double sum = 0.0;
            for (int i = 0; i < n_logits; i++) {
                sum += ctx->candidates[i].prob;
            }
            if (sum > 0.0) {
                double inv_s = 1.0 / sum;
                for (int i = 0; i < n_logits; i++) {
                    ctx->candidates[i].prob = (float)(ctx->candidates[i].prob * inv_s);
                }
            }
        }
        float min_p = cfg->min_p;
        if (min_p > 0.0f) {
            float max_prob = 0.0f;
            for (int i = 0; i < n_logits; i++) {
                if (ctx->candidates[i].prob > max_prob) max_prob = ctx->candidates[i].prob;
            }
            float threshold = min_p * max_prob;
            for (int i = 0; i < n_logits; i++) {
                if (ctx->candidates[i].prob < threshold) ctx->candidates[i].prob = 0.0f;
            }
            double sum = 0.0;
            for (int i = 0; i < n_logits; i++) {
                sum += ctx->candidates[i].prob;
            }
            if (sum > 0.0) {
                double inv_s = 1.0 / sum;
                for (int i = 0; i < n_logits; i++) {
                    ctx->candidates[i].prob = (float)(ctx->candidates[i].prob * inv_s);
                }
            }
        }
        float typical_p = cfg->typical_p;
        if (typical_p > 0.0f && typical_p < 1.0f) {
            double entropy = 0.0;
            for (int i = 0; i < n_logits; i++) {
                if (ctx->candidates[i].prob > 0.0f) {
                    entropy -= ctx->candidates[i].prob * log(ctx->candidates[i].prob);
                }
            }
            typical_entry *entries = malloc(n_logits * sizeof(typical_entry));
            if (entries) {
                for (int i = 0; i < n_logits; i++) {
                    double s = ctx->candidates[i].prob > 0.0f ? -log(ctx->candidates[i].prob) : 100.0;
                    entries[i].prob = ctx->candidates[i].prob;
                    entries[i].idx = i;
                    entries[i].delta = fabs(s - entropy);
                }
                qsort(entries, n_logits, sizeof(typical_entry), cmp_typical_delta);
                double cumsum = 0.0;
                int cutoff = n_logits;
                for (int i = 0; i < n_logits; i++) {
                    cumsum += entries[i].prob;
                    if (cumsum >= typical_p) {
                        cutoff = i + 1;
                        break;
                    }
                }
                for (int i = 0; i < n_logits; i++) {
                    ctx->candidates[i].prob = 0.0f;
                }
                for (int i = 0; i < cutoff; i++) {
                    ctx->candidates[entries[i].idx].prob = entries[i].prob;
                }
                free(entries);
                double sum = 0.0;
                for (int i = 0; i < n_logits; i++) {
                    sum += ctx->candidates[i].prob;
                }
                if (sum > 0.0) {
                    double inv_s = 1.0 / sum;
                    for (int i = 0; i < n_logits; i++) {
                        ctx->candidates[i].prob = (float)(ctx->candidates[i].prob * inv_s);
                    }
                }
            }
        }
        float mirostat_tau = cfg->mirostat_tau;
        float mirostat_eta = cfg->mirostat_eta;
        if (mirostat_tau > 0.0f) {
            qsort(ctx->candidates, n_logits, sizeof(struct olm_sampler_candidate), cmp_candidate_prob_desc);
            double cumsum = 0.0;
            int k = n_logits;
            float miu = ctx->mirostat_miu;
            double eps = 1.0 - exp(-miu);
            if (eps <= 0.0) eps = 1.0;
            for (int i = 0; i < n_logits; i++) {
                cumsum += ctx->candidates[i].prob;
                if (cumsum >= eps) {
                    k = i + 1;
                    break;
                }
            }
            if (k < 1) k = 1;
            double max_surprisal = log((double)k + 1.0);
            double scaling = mirostat_tau / max_surprisal;
            if (scaling < 0.1) scaling = 0.1;
            if (scaling > 10.0) scaling = 10.0;
            for (int i = 0; i < n_logits; i++) {
                ctx->candidates[i].logit = (float)(ctx->candidates[i].logit * scaling);
            }
            max_val = -INFINITY;
            for (int i = 0; i < n_logits; i++) {
                if ((double)ctx->candidates[i].logit > max_val) max_val = (double)ctx->candidates[i].logit;
            }
            softmax_sum = 0.0;
            for (int i = 0; i < n_logits; i++) {
                double e = exp((double)ctx->candidates[i].logit - max_val);
                ctx->candidates[i].prob = (float)e;
                softmax_sum += e;
            }
            if (softmax_sum > 0.0) {
                double inv_ss = 1.0 / softmax_sum;
                for (int i = 0; i < n_logits; i++) {
                    ctx->candidates[i].prob = (float)(ctx->candidates[i].prob * inv_ss);
                }
            }
        }
        float xtc_prob = cfg->xtc_probability;
        if (xtc_prob > 0.0f) {
            double r = uniform01(&ctx->seed);
            if (r < xtc_prob) {
                float threshold = cfg->xtc_threshold;
                int kept = 0;
                for (int i = 0; i < n_logits; i++) {
                    if (ctx->candidates[i].prob > threshold) {
                        ctx->candidates[i].prob = 0.0f;
                    } else {
                        kept++;
                    }
                }
                if (kept > 0) {
                    double sum = 0.0;
                    for (int i = 0; i < n_logits; i++) {
                        sum += ctx->candidates[i].prob;
                    }
                    if (sum > 0.0) {
                        double inv_s = 1.0 / sum;
                        for (int i = 0; i < n_logits; i++) {
                            ctx->candidates[i].prob = (float)(ctx->candidates[i].prob * inv_s);
                        }
                    }
                } else {
                    for (int i = 0; i < n_logits; i++) {
                        if (ctx->candidates[i].prob > threshold) {
                            ctx->candidates[i].prob = 1.0f;
                        }
                    }
                    double sum = 0.0;
                    for (int i = 0; i < n_logits; i++) {
                        sum += ctx->candidates[i].prob;
                    }
                    if (sum > 0.0) {
                        double inv_s = 1.0 / sum;
                        for (int i = 0; i < n_logits; i++) {
                            ctx->candidates[i].prob = (float)(ctx->candidates[i].prob * inv_s);
                        }
                    }
                }
            }
        }
        if (cfg->dry_multiplier != 0.0f && cfg->dry_allowed_length > 1 && total_prev >= cfg->dry_allowed_length) {
            int len = cfg->dry_allowed_length;
            int context_start = total_prev - cfg->dry_penalty_last_n;
            if (context_start < 0) context_start = 0;
            int prefix_start = total_prev - len + 1;
            for (int t = 0; t < n_logits; t++) {
                int count = 0;
                for (int j = context_start; j <= total_prev - len; j++) {
                    int match = 1;
                    for (int k = 0; k < len - 1; k++) {
                        int pt = get_prev_token(tokens, n_tokens, output, j + k);
                        int ct = get_prev_token(tokens, n_tokens, output, prefix_start + k);
                        if (pt != ct) {
                            match = 0;
                            break;
                        }
                    }
                    if (match) {
                        int nt = get_prev_token(tokens, n_tokens, output, j + len - 1);
                        if (nt == t) count++;
                    }
                }
                if (count > 0) {
                    ctx->candidates[t].logit -= cfg->dry_multiplier * powf(cfg->dry_base, (float)count);
                }
            }
            max_val = -INFINITY;
            for (int i = 0; i < n_logits; i++) {
                if ((double)ctx->candidates[i].logit > max_val) max_val = (double)ctx->candidates[i].logit;
            }
            softmax_sum = 0.0;
            for (int i = 0; i < n_logits; i++) {
                double e = exp((double)ctx->candidates[i].logit - max_val);
                ctx->candidates[i].prob = (float)e;
                softmax_sum += e;
            }
            if (softmax_sum > 0.0) {
                double inv_ss = 1.0 / softmax_sum;
                for (int i = 0; i < n_logits; i++) {
                    ctx->candidates[i].prob = (float)(ctx->candidates[i].prob * inv_ss);
                }
            }
        }
        double rand_val = uniform01(&ctx->seed);
        double cumsum = 0.0;
        int chosen = n_logits - 1;
        for (int i = 0; i < n_logits; i++) {
            cumsum += ctx->candidates[i].prob;
            if (rand_val < cumsum) {
                chosen = ctx->candidates[i].token;
                break;
            }
        }
        if (mirostat_tau > 0.0f) {
            float sampled_prob = 0.0f;
            for (int i = 0; i < n_logits; i++) {
                if (ctx->candidates[i].token == chosen) {
                    sampled_prob = ctx->candidates[i].prob;
                    break;
                }
            }
            if (sampled_prob > 0.0f) {
                double observed_surprisal = -log(sampled_prob);
                ctx->mirostat_miu += mirostat_eta * (float)(observed_surprisal - mirostat_tau);
            }
        }
        output[o] = chosen;
    }
}
