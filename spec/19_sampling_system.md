# QICF Spec Part 19: Advanced Sampling System

This document specifies the comprehensive sampling pipeline implemented in **ollasm** for controlling token generation quality.

## 1. Sampling Pipeline (Order of Application)

```
logits → Logit Bias → Repetition Penalty → Frequency Penalty → Presence Penalty
       → Temperature → Top-K → Softmax → Top-P → Min-P → Typical
       → Mirostat v2 → XTC → DRY → Sample
```

## 2. Core Samplers

| Sampler | Parameter | Description |
|---|---|---|
| Temperature | `temperature` | Scale logits: `logit /= T`. T→0 = greedy, T→∞ = uniform. |
| Top-K | `top_k` | Keep only top K logits by value. |
| Top-P | `top_p` | Keep smallest set with cumulative prob ≥ P. |
| Min-P | `min_p` | Keep tokens with prob ≥ min_p × max_prob. |
| Typical | `typical_p` | Keep tokens within entropy-based typicality threshold. |

## 3. Penalty Samplers

| Sampler | Formula | Effect |
|---|---|---|
| Repetition | `logit /= penalty` (if > 0), `logit *= penalty` (if < 0) | Discourages immediate repetition |
| Frequency | `logit -= freq_penalty × count` | Reduces score of frequently repeated tokens |
| Presence | `logit -= presence_penalty` (if seen) | Flat penalty per unique token seen |

## 4. Advanced Samplers

### Mirostat v2
Adaptive entropy-based temperature sampling:
- **tau**: Target perplexity (lower = more focused).
- **eta**: Learning rate for temperature adjustment.
- Tracks running estimate of generated text entropy, adjusts temperature to maintain target.

### XTC (eXclude Top Context)
- **xtc_probability**: Chance of activating XTC.
- **xtc_threshold**: Probability threshold. Tokens above this are excluded.
- Sampling happens from the remaining low-probability tokens.

### DRY (Don't Repeat Yourself)
- Penalizes repeating n-gram sequences.
- **dry_multiplier**: Strength of penalty.
- **dry_base**: Base for repetition penalty calculation.
- **dry_allowed_length**: N-gram length to check.

## 5. Utility Functions

- `olm_sampler_softmax`: `exp(x_i - max) / sum(exp(x_j - max))` for numerical stability.
- `olm_sampler_renormalize`: Normalize probabilities to sum to 1.0.
- `olm_sampler_sample`: Stochastic sampling using xorshift64* PRNG.
- `olm_sampler_sample_greedy`: Return index of maximum logit.
- `olm_sampler_apply_logit_bias`: Add fixed bias values to specific token logits.

## 6. Implementation

- Written in C for performance: `ollasm-core/src/core/ollasm-sampler.c`
- Rust FFI wrapper: `ollasm-core/src/orchestrator/src/sampler.rs`
- All samplers operate on raw float32 logit arrays in-place.
- Uses double precision for cumulative probability calculations.
