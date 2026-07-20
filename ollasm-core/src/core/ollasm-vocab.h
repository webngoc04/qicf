#ifndef OLLASM_VOCAB_H
#define OLLASM_VOCAB_H

#include "ollasm-types.h"
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#define OLM_VOCAB_MAX_TOKEN_SIZE 256
#define OLM_VOCAB_MAX_SPECIAL 32
#define OLM_VOCAB_MAX_BPE_RANKS 100000
#define OLM_VOCAB_MAX_SCORES 200000

enum olm_vocab_type {
    OLM_VOCAB_NONE = 0,
    OLM_VOCAB_BPE  = 1,
    OLM_VOCAB_SPM  = 2,
    OLM_VOCAB_WPM  = 3,
    OLM_VOCAB_UGM  = 4,
    OLM_VOCAB_RWKV = 5,
};

struct olm_vocab_token {
    uint32_t id;
    char     text[OLM_VOCAB_MAX_TOKEN_SIZE];
    float    score;
    uint32_t attr;
};

struct olm_vocab {
    enum olm_vocab_type type;
    struct olm_vocab_token *tokens;
    int n_tokens;
    int capacity;

    int32_t token_bos;
    int32_t token_eos;
    int32_t token_eot;
    int32_t token_sep;
    int32_t token_nl;
    int32_t token_pad;
    int32_t token_mask;
    int32_t token_fim_pre;
    int32_t token_fim_suf;
    int32_t token_fim_mid;
    int32_t token_fim_pad;

    int32_t special_ids[OLM_VOCAB_MAX_SPECIAL];
    int     n_special;

    struct {
        uint32_t a;
        uint32_t b;
        int      rank;
    } *bpe_ranks;
    int n_bpe_ranks;

    struct {
        uint32_t id;
        float    score;
    } *unigram_scores;
    int n_unigram_scores;
    float unigram_min_score;
};

struct olm_vocab *olm_vocab_init(void);
void olm_vocab_free(struct olm_vocab *vocab);

int  olm_vocab_add_token(struct olm_vocab *vocab, const char *text, float score);
void olm_vocab_set_special(struct olm_vocab *vocab, int32_t id, int which);
int  olm_vocab_token_bos(const struct olm_vocab *vocab);
int  olm_vocab_token_eos(const struct olm_vocab *vocab);
int  olm_vocab_n_tokens(const struct olm_vocab *vocab);
int  olm_vocab_find_token(const struct olm_vocab *vocab, const char *text);
int  olm_vocab_id_to_token(const struct olm_vocab *vocab, int id, char *out, int max_len);

bool olm_vocab_add_bpe_rank(struct olm_vocab *vocab, uint32_t a, uint32_t b, int rank);

int  olm_vocab_encode_bpe(const struct olm_vocab *vocab, const char *text, int32_t *output, int max_tokens);
int  olm_vocab_encode_spm(const struct olm_vocab *vocab, const char *text, int32_t *output, int max_tokens);
int  olm_vocab_encode(const struct olm_vocab *vocab, const char *text, int32_t *output, int max_tokens);
int  olm_vocab_decode(const struct olm_vocab *vocab, const int32_t *tokens, int n_tokens, char *text, int max_len);

bool olm_vocab_is_eog(const struct olm_vocab *vocab, int token);

struct olm_vocab *olm_vocab_load_from_model_file(const char *path);

#endif
