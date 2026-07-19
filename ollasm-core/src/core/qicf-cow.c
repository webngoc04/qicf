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

uint64_t qicf_cow_committed_count(const struct qicf_cow_training_context *tc) {
    if (!tc) return 0;
    return tc->num_committed;
}

bool qicf_cow_commit_to_disk(struct qicf_cow_training_context *tc, const char *file_path) {
    if (!tc || !tc->ctx || !file_path) return false;

    FILE *f = fopen(file_path, "r+b");
    if (!f) return false;

    for (uint64_t i = 0; i < tc->num_snapshots; i++) {
        struct qicf_cow_snapshot *snap = &tc->snapshots[i];
        if (!snap->valid) continue;

        struct qicf_node_entry *entry = &tc->ctx->nodes[snap->node_id];

        uint32_t current_csum = qicf_node_checksum(entry->data, entry->data_capacity);
        if (current_csum == snap->original_checksum) continue;

        fseek(f, 0, SEEK_END);
        long new_offset = ftell(f);

        size_t written = fwrite(entry->data, 1, entry->data_capacity, f);
        if (written != entry->data_capacity) {
            fclose(f);
            return false;
        }

        entry->file_data_offset = (uint64_t)new_offset;
        entry->info.data_offset = (uint64_t)new_offset;
        entry->info.checksum = current_csum;

        snap->original_checksum = current_csum;
        tc->num_committed++;
    }

    if (fclose(f) != 0) return false;

    for (uint64_t i = 0; i < tc->num_snapshots; i++) {
        tc->snapshots[i].valid = false;
    }
    tc->num_snapshots = 0;

    return true;
}

bool qicf_cow_sever_link(struct qicf_cow_training_context *tc, uint64_t node_id) {
    if (!tc || !tc->ctx) return false;
    if (node_id >= tc->ctx->n_nodes) return false;

    struct qicf_node_entry *entry = &tc->ctx->nodes[node_id];

    free(entry->data);
    entry->data = NULL;
    entry->data_capacity = 0;
    entry->info.data_size = 0;
    entry->info.tag_hash = 0;
    entry->info.checksum = 0;

    uint64_t total_nodes = tc->ctx->n_nodes;
    for (uint64_t i = 0; i < total_nodes; i++) {
        struct qicf_node_entry *other = &tc->ctx->nodes[i];
        if (other->info.tag_hash == entry->info.tag_hash && i != node_id) {
            other->info.tag_hash = 0;
        }
    }

    // Update index tree root to skip this node
    if (tc->ctx->header.index_tree_root > 0 &&
        tc->ctx->header.index_tree_root < tc->ctx->n_tree_nodes) {
        struct qicf_index_tree_node *root = &tc->ctx->tree_nodes[tc->ctx->header.index_tree_root];
        for (uint64_t k = 0; k < root->key_count; k++) {
            if (root->values[k] == node_id) {
                root->values[k] = (uint64_t)-1;
            }
        }
    }

    return true;
}

bool qicf_cow_density_compact_node(struct qicf_cow_training_context *tc,
                                    uint64_t node_id, uint8_t target_bit_width) {
    if (!tc || !tc->ctx) return false;
    if (node_id >= tc->ctx->n_nodes) return false;

    struct qicf_node_entry *entry = &tc->ctx->nodes[node_id];
    if (!entry->data || entry->data_capacity == 0) return false;

    uint64_t num_elements = entry->data_capacity / sizeof(float);
    if (num_elements == 0) return false;

    size_t new_size = num_elements * target_bit_width / 8;
    if (new_size < 1) new_size = 1;
    if (new_size >= entry->data_capacity) return true;

    void *compacted = malloc(new_size);
    if (!compacted) return false;

    const float *src = (const float *)entry->data;
    uint8_t *dst = (uint8_t *)compacted;

    if (target_bit_width >= 8) {
        size_t copy = new_size < entry->data_capacity ? new_size : entry->data_capacity;
        memcpy(dst, src, copy);
    } else if (target_bit_width == 4) {
        for (uint64_t i = 0; i < num_elements; i += 2) {
            uint8_t lo = (uint8_t)(src[i] * 15.0f);
            uint8_t hi = (i + 1 < num_elements) ? (uint8_t)(src[i + 1] * 15.0f) : 0;
            dst[i / 2] = (hi << 4) | lo;
        }
    } else {
        for (uint64_t i = 0; i < num_elements; i++) {
            uint8_t byte_idx = i / 8;
            uint8_t bit_idx = i % 8;
            if (byte_idx >= new_size) break;
            if (src[i] > 0.0f) {
                dst[byte_idx] |= (1 << bit_idx);
            }
        }
    }

    entry->info.checksum = qicf_node_checksum(compacted, new_size);
    entry->info.quant_type = (target_bit_width <= 2) ? OLM_TYPE_Q2_K :
                             (target_bit_width <= 4) ? OLM_TYPE_Q4_0 :
                             (target_bit_width <= 8) ? OLM_TYPE_Q8_0 : OLM_TYPE_F32;
    entry->info.data_size = new_size;

    free(entry->data);
    entry->data = compacted;
    entry->data_capacity = new_size;

    return true;
}
