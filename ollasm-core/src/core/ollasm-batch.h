#ifndef OLLASM_BATCH_H
#define OLLASM_BATCH_H

#include "ollasm-types.h"
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#define OLM_BATCH_MAX_TOKENS 4096
#define OLM_BATCH_MAX_SEQUENCES 128
#define OLM_BATCH_MAX_CELLS 4096

struct olm_batch_cell {
    int32_t token;
    int32_t seq_id;
    int32_t pos;
    bool    embd;
};

struct olm_batch {
    struct olm_batch_cell *cells;
    int n_tokens;
    int n_seq;
    int capacity;

    int32_t *logits;
    int n_logits;
};

struct olm_batch *olm_batch_init(int capacity);
void olm_batch_free(struct olm_batch *batch);

int  olm_batch_add(struct olm_batch *batch, int32_t token, int32_t seq_id, int32_t pos, bool embd);
void olm_batch_clear(struct olm_batch *batch);
void olm_batch_remove_seq(struct olm_batch *batch, int32_t seq_id);
void olm_batch_copy_seq(struct olm_batch *batch, int32_t src, int32_t dst);
int  olm_batch_count_seq(const struct olm_batch *batch, int32_t seq_id);
int  olm_batch_last_token(const struct olm_batch *batch, int32_t seq_id);

struct olm_sequence {
    int32_t *tokens;
    int n_tokens;
    int32_t seq_id;
    int capacity;
};

struct olm_sequence *olm_seq_init(int32_t seq_id, int capacity);
void olm_seq_free(struct olm_sequence *seq);
bool olm_seq_push(struct olm_sequence *seq, int32_t token);
void olm_seq_clear(struct olm_sequence *seq);
void olm_seq_copy_from(struct olm_sequence *seq, const struct olm_sequence *src);
void olm_seq_keep(struct olm_sequence *seq, int n_keep);

#endif
