#include "ollasm-batch.h"
#include <stdlib.h>
#include <string.h>

struct olm_batch *olm_batch_init(int capacity) {
    if (capacity <= 0) capacity = 1;
    struct olm_batch *batch = malloc(sizeof(struct olm_batch));
    if (!batch) return NULL;
    batch->cells = malloc(sizeof(struct olm_batch_cell) * (size_t)capacity);
    if (!batch->cells) {
        free(batch);
        return NULL;
    }
    batch->n_tokens = 0;
    batch->n_seq = 0;
    batch->capacity = capacity;
    batch->logits = NULL;
    batch->n_logits = 0;
    return batch;
}

void olm_batch_free(struct olm_batch *batch) {
    if (!batch) return;
    free(batch->cells);
    free(batch->logits);
    free(batch);
}

int olm_batch_add(struct olm_batch *batch, int32_t token, int32_t seq_id, int32_t pos, bool embd) {
    if (!batch) return -1;
    if (batch->n_tokens >= batch->capacity) {
        int new_cap = batch->capacity * 2;
        struct olm_batch_cell *new_cells = realloc(batch->cells, sizeof(struct olm_batch_cell) * (size_t)new_cap);
        if (!new_cells) return -1;
        batch->cells = new_cells;
        batch->capacity = new_cap;
    }
    batch->cells[batch->n_tokens].token = token;
    batch->cells[batch->n_tokens].seq_id = seq_id;
    batch->cells[batch->n_tokens].pos = pos;
    batch->cells[batch->n_tokens].embd = embd;
    batch->n_tokens++;
    if (seq_id + 1 > batch->n_seq) batch->n_seq = seq_id + 1;
    return batch->n_tokens;
}

void olm_batch_clear(struct olm_batch *batch) {
    if (!batch) return;
    batch->n_tokens = 0;
}

void olm_batch_remove_seq(struct olm_batch *batch, int32_t seq_id) {
    if (!batch || batch->n_tokens <= 0) return;
    int write = 0;
    for (int read = 0; read < batch->n_tokens; read++) {
        if (batch->cells[read].seq_id != seq_id) {
            batch->cells[write++] = batch->cells[read];
        }
    }
    batch->n_tokens = write;
}

void olm_batch_copy_seq(struct olm_batch *batch, int32_t src, int32_t dst) {
    if (!batch) return;
    int count = 0;
    for (int i = 0; i < batch->n_tokens; i++) {
        if (batch->cells[i].seq_id == src) count++;
    }
    if (count == 0) return;
    while (batch->n_tokens + count > batch->capacity) {
        int new_cap = batch->capacity * 2;
        struct olm_batch_cell *new_cells = realloc(batch->cells, sizeof(struct olm_batch_cell) * (size_t)new_cap);
        if (!new_cells) return;
        batch->cells = new_cells;
        batch->capacity = new_cap;
    }
    for (int i = 0; i < batch->n_tokens; i++) {
        if (batch->cells[i].seq_id == src) {
            batch->cells[batch->n_tokens].token = batch->cells[i].token;
            batch->cells[batch->n_tokens].seq_id = dst;
            batch->cells[batch->n_tokens].pos = batch->cells[i].pos;
            batch->cells[batch->n_tokens].embd = batch->cells[i].embd;
            batch->n_tokens++;
        }
    }
    if (dst + 1 > batch->n_seq) batch->n_seq = dst + 1;
}

int olm_batch_count_seq(const struct olm_batch *batch, int32_t seq_id) {
    if (!batch) return 0;
    int count = 0;
    for (int i = 0; i < batch->n_tokens; i++) {
        if (batch->cells[i].seq_id == seq_id) count++;
    }
    return count;
}

int olm_batch_last_token(const struct olm_batch *batch, int32_t seq_id) {
    if (!batch) return -1;
    for (int i = batch->n_tokens - 1; i >= 0; i--) {
        if (batch->cells[i].seq_id == seq_id) return batch->cells[i].token;
    }
    return -1;
}

struct olm_sequence *olm_seq_init(int32_t seq_id, int capacity) {
    if (capacity <= 0) capacity = 1;
    struct olm_sequence *seq = malloc(sizeof(struct olm_sequence));
    if (!seq) return NULL;
    seq->tokens = malloc(sizeof(int32_t) * (size_t)capacity);
    if (!seq->tokens) {
        free(seq);
        return NULL;
    }
    seq->n_tokens = 0;
    seq->seq_id = seq_id;
    seq->capacity = capacity;
    return seq;
}

void olm_seq_free(struct olm_sequence *seq) {
    if (!seq) return;
    free(seq->tokens);
    free(seq);
}

bool olm_seq_push(struct olm_sequence *seq, int32_t token) {
    if (!seq) return false;
    if (seq->n_tokens >= seq->capacity) {
        int new_cap = seq->capacity * 2;
        int32_t *new_tokens = realloc(seq->tokens, sizeof(int32_t) * (size_t)new_cap);
        if (!new_tokens) return false;
        seq->tokens = new_tokens;
        seq->capacity = new_cap;
    }
    seq->tokens[seq->n_tokens++] = token;
    return true;
}

void olm_seq_clear(struct olm_sequence *seq) {
    if (!seq) return;
    seq->n_tokens = 0;
}

void olm_seq_copy_from(struct olm_sequence *seq, const struct olm_sequence *src) {
    if (!seq || !src) return;
    if (seq->capacity < src->n_tokens) {
        int new_cap = src->n_tokens;
        int32_t *new_tokens = realloc(seq->tokens, sizeof(int32_t) * (size_t)new_cap);
        if (!new_tokens) return;
        seq->tokens = new_tokens;
        seq->capacity = new_cap;
    }
    memcpy(seq->tokens, src->tokens, sizeof(int32_t) * (size_t)src->n_tokens);
    seq->n_tokens = src->n_tokens;
}

void olm_seq_keep(struct olm_sequence *seq, int n_keep) {
    if (!seq) return;
    if (n_keep < 0) n_keep = 0;
    if (n_keep < seq->n_tokens) seq->n_tokens = n_keep;
}
