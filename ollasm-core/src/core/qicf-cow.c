#define _POSIX_C_SOURCE 200809L
#include "qicf-cow.h"
#include <stdlib.h>
#include <string.h>

struct qicf_cow_training_context *qicf_cow_init(struct qicf_context *ctx) {
    if (!ctx) return NULL;
    struct qicf_cow_training_context *tc = calloc(1, sizeof(*tc));
    if (!tc) return NULL;
    tc->ctx = ctx;
    tc->num_snapshots = 0;
    tc->num_committed = 0;
    tc->num_rolled_back = 0;
    tc->training_step = 0;
    return tc;
}

void qicf_cow_free(struct qicf_cow_training_context *tc) {
    if (!tc) return;
    for (uint64_t i = 0; i < tc->num_snapshots; i++) {
        if (tc->snapshots[i].data_snapshot) {
            free(tc->snapshots[i].data_snapshot);
            tc->snapshots[i].data_snapshot = NULL;
        }
    }
    free(tc);
}

bool qicf_cow_snapshot_node(struct qicf_cow_training_context *tc, uint64_t node_id) {
    if (!tc || !tc->ctx) return false;
    if (node_id >= tc->ctx->n_nodes) return false;

    if (tc->num_snapshots >= QICF_COW_MAX_SNAPSHOTS) return false;

    struct qicf_cow_snapshot *snap = &tc->snapshots[tc->num_snapshots];
    memset(snap, 0, sizeof(*snap));

    struct qicf_node_entry *entry = &tc->ctx->nodes[node_id];
    snap->node_id = node_id;
    snap->data_size = entry->data_capacity;
    snap->original_checksum = entry->info.checksum;
    snap->original_tag_hash = entry->info.tag_hash;

    if (entry->data_capacity > 0 && entry->data) {
        snap->data_snapshot = malloc(entry->data_capacity);
        if (!snap->data_snapshot) return false;
        memcpy(snap->data_snapshot, entry->data, entry->data_capacity);
    } else {
        snap->data_snapshot = NULL;
    }

    snap->valid = true;
    tc->num_snapshots++;
    return true;
}

bool qicf_cow_write_node_data(struct qicf_cow_training_context *tc,
                               uint64_t node_id,
                               const void *new_data,
                               size_t new_data_size) {
    if (!tc || !tc->ctx) return false;
    if (node_id >= tc->ctx->n_nodes) return false;

    struct qicf_node_entry *entry = &tc->ctx->nodes[node_id];

    bool found = false;
    for (uint64_t i = 0; i < tc->num_snapshots; i++) {
        if (tc->snapshots[i].node_id == node_id && tc->snapshots[i].valid) {
            found = true;
            break;
        }
    }
    if (!found) {
        if (!qicf_cow_snapshot_node(tc, node_id)) return false;
    }

    void *new_buf = NULL;
    if (new_data_size > 0 && new_data) {
        new_buf = malloc(new_data_size);
        if (!new_buf) return false;
        memcpy(new_buf, new_data, new_data_size);
    }

    free(entry->data);
    entry->data = new_buf;
    entry->data_capacity = new_data_size;
    entry->info.data_size = new_data_size;
    entry->info.data_offset = 0;

    entry->info.checksum = (new_data_size > 0 && new_data)
        ? qicf_node_checksum(new_data, new_data_size) : 0;

    return true;
}

bool qicf_cow_commit(struct qicf_cow_training_context *tc) {
    if (!tc || !tc->ctx) return false;

    for (uint64_t i = 0; i < tc->num_snapshots; i++) {
        struct qicf_cow_snapshot *snap = &tc->snapshots[i];
        if (!snap->valid) continue;

        uint32_t expected = snap->original_checksum;
        uint32_t actual = qicf_node_checksum(
            tc->ctx->nodes[snap->node_id].data,
            tc->ctx->nodes[snap->node_id].data_capacity);

        if (actual != expected) {
            snap->original_checksum = actual;
            snap->original_tag_hash = tc->ctx->nodes[snap->node_id].info.tag_hash;
            tc->num_committed++;
        }
    }

    return true;
}

bool qicf_cow_rollback(struct qicf_cow_training_context *tc) {
    if (!tc || !tc->ctx) return false;

    for (uint64_t i = 0; i < tc->num_snapshots; i++) {
        struct qicf_cow_snapshot *snap = &tc->snapshots[i];
        if (!snap->valid) continue;

        struct qicf_node_entry *entry = &tc->ctx->nodes[snap->node_id];

        free(entry->data);
        entry->data = NULL;
        entry->data_capacity = 0;

        if (snap->data_snapshot && snap->data_size > 0) {
            entry->data = malloc(snap->data_size);
            if (entry->data) {
                memcpy(entry->data, snap->data_snapshot, snap->data_size);
                entry->data_capacity = snap->data_size;
            }
        }

        entry->info.data_size = snap->data_size;
        entry->info.checksum = snap->original_checksum;
        entry->info.tag_hash = snap->original_tag_hash;

        snap->valid = false;
        tc->num_rolled_back++;
    }

    tc->num_snapshots = 0;
    return true;
}

bool qicf_cow_verify_node(const struct qicf_cow_training_context *tc, uint64_t node_id) {
    if (!tc || !tc->ctx) return false;
    if (node_id >= tc->ctx->n_nodes) return false;

    struct qicf_node_entry *entry = &tc->ctx->nodes[node_id];
    if (!entry->data || entry->data_capacity == 0) {
        return entry->info.checksum == 0;
    }

    uint32_t computed = qicf_node_checksum(entry->data, entry->data_capacity);
    return computed == entry->info.checksum;
}

uint32_t qicf_cow_active_snapshot_count(const struct qicf_cow_training_context *tc) {
    if (!tc) return 0;
    uint32_t count = 0;
    for (uint64_t i = 0; i < tc->num_snapshots; i++) {
        if (tc->snapshots[i].valid) count++;
    }
    return count;
}
