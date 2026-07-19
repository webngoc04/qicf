#ifndef QICF_COW_H
#define QICF_COW_H

#include "qicf-format.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define QICF_COW_MAX_SNAPSHOTS 65536

struct qicf_cow_snapshot {
    uint64_t node_id;
    void    *data_snapshot;
    size_t   data_size;
    uint64_t original_checksum;
    uint64_t original_tag_hash;
    bool     valid;
};

struct qicf_cow_training_context {
    struct qicf_context *ctx;
    struct qicf_cow_snapshot snapshots[QICF_COW_MAX_SNAPSHOTS];
    uint64_t num_snapshots;
    uint64_t num_committed;
    uint64_t num_rolled_back;
    uint64_t training_step;
};

struct qicf_cow_training_context *qicf_cow_init(struct qicf_context *ctx);
void qicf_cow_free(struct qicf_cow_training_context *tc);

bool qicf_cow_snapshot_node(struct qicf_cow_training_context *tc, uint64_t node_id);

bool qicf_cow_write_node_data(struct qicf_cow_training_context *tc,
                               uint64_t node_id,
                               const void *new_data,
                               size_t new_data_size);

bool qicf_cow_commit(struct qicf_cow_training_context *tc);

bool qicf_cow_rollback(struct qicf_cow_training_context *tc);

bool qicf_cow_verify_node(const struct qicf_cow_training_context *tc, uint64_t node_id);

uint32_t qicf_cow_active_snapshot_count(const struct qicf_cow_training_context *tc);
uint64_t qicf_cow_committed_count(const struct qicf_cow_training_context *tc);

bool qicf_cow_commit_to_disk(struct qicf_cow_training_context *tc, const char *file_path);
bool qicf_cow_sever_link(struct qicf_cow_training_context *tc, uint64_t node_id);
bool qicf_cow_density_compact_node(struct qicf_cow_training_context *tc, uint64_t node_id, uint8_t target_bit_width);

#endif
