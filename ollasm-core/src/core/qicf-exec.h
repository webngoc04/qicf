#ifndef QICF_EXEC_H
#define QICF_EXEC_H

#include "qicf-format.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <pthread.h>

#define QICF_EXEC_MAX_SHARDS      64
#define QICF_EXEC_MAX_THREADS     64
#define QICF_EXEC_MAX_TOKENS      2048
#define QICF_EXEC_MAX_MASKED      1024
#define QICF_EXEC_MAX_NODES_PER_SHARD 4096
#define QICF_EXEC_BLOCK_SIZE      4096
#define QICF_EXEC_VRAM_TRACK_NODES 4096

enum qicf_vram_compact_state {
    QICF_VRAM_ACTIVE,
    QICF_VRAM_SLEEP,
    QICF_VRAM_EVICTED,
};

enum qicf_mem_type {
    QICF_MEM_CPU,
    QICF_MEM_GPU,
    QICF_MEM_MAPPED,
};

struct qicf_mem_region {
    void          *addr;
    size_t         size;
    size_t         file_offset;
    enum qicf_mem_type mem_type;
    int            fd;
    bool           is_dirty;
};

struct qicf_exec_shard {
    uint64_t       block_id;
    struct qicf_mem_region region;
    struct qicf_coord coord_origin;
    int            node_count;
    uint64_t      *node_ids;
    bool           active;
};

struct qicf_exec_context {
    struct qicf_context *qicf_ctx;
    char          *file_path;

    uint32_t       num_shards;
    struct qicf_exec_shard shards[QICF_EXEC_MAX_SHARDS];

    uint32_t       num_threads;
    pthread_t      threads[QICF_EXEC_MAX_THREADS];

    uint64_t       num_tokens;
    int32_t        tokens[QICF_EXEC_MAX_TOKENS];

    size_t         gpu_mem_used;
    size_t         gpu_mem_total;

    struct qicf_mem_region mmap_regions[QICF_EXEC_MAX_SHARDS];
    int            num_mmap_regions;

    int32_t        sandwich_left_anchor;
    int32_t        sandwich_right_anchor;
    uint64_t       num_masked_positions;
    int32_t        masked_positions[QICF_EXEC_MAX_MASKED];
    int32_t        sandwich_output[QICF_EXEC_MAX_TOKENS];
    uint64_t       num_sandwich_output;

    uint64_t       vram_activation_freq[QICF_EXEC_VRAM_TRACK_NODES];
    float          vram_activation_magnitude[QICF_EXEC_VRAM_TRACK_NODES];
    enum qicf_vram_compact_state vram_node_state[QICF_EXEC_VRAM_TRACK_NODES];
    uint64_t       vram_total_runs;
    size_t         vram_pruned_bytes;
    uint64_t       vram_sleep_count;
};

enum qicf_exec_token {
    QICF_EXEC_TOKEN_F32   = 0,
    QICF_EXEC_TOKEN_Q4_0 = 1,
    QICF_EXEC_TOKEN_Q8_0 = 2,
};

struct qicf_exec_token_buf {
    enum qicf_exec_token type;
    void   *data;
    size_t  len;
    size_t  capacity;
};

struct qicf_exec_context *qicf_exec_init(const char *file_path);
void qicf_exec_free(struct qicf_exec_context *ctx);

bool qicf_exec_mmap_block(struct qicf_exec_context *ctx, uint64_t block_id);
bool qicf_exec_munmap_block(struct qicf_exec_context *ctx, uint64_t block_id);

bool qicf_exec_decode_prompt(struct qicf_exec_context *ctx, const int32_t *input_tokens, uint64_t num_tokens);

bool qicf_exec_duplicate_token(struct qicf_exec_context *ctx, int32_t token, uint32_t num_shards);
bool qicf_exec_multi_threaded_run(struct qicf_exec_context *ctx);

int  qicf_exec_active_shard_count(const struct qicf_exec_context *ctx);
bool qicf_exec_activate_shard(struct qicf_exec_context *ctx, uint64_t block_id);
void qicf_exec_deactivate_shard(struct qicf_exec_context *ctx, uint64_t block_id);

typedef void (*qicf_exec_shard_fn)(struct qicf_exec_context *ctx, struct qicf_exec_shard *shard, int thread_id, void *userdata);
bool qicf_exec_parallel_for(struct qicf_exec_context *ctx, uint32_t num_shards, qicf_exec_shard_fn func, void *userdata);

void *qicf_exec_get_node_data(const struct qicf_exec_context *ctx, uint64_t node_id, size_t *out_size);

bool qicf_exec_set_sandwich_anchors(struct qicf_exec_context *ctx, int32_t left_anchor, int32_t right_anchor);
bool qicf_exec_set_masked_positions(struct qicf_exec_context *ctx, const int32_t *positions, uint64_t count);
bool qicf_exec_sandwich_generate(struct qicf_exec_context *ctx, uint32_t num_middle_tokens);
const int32_t *qicf_exec_get_sandwich_output(const struct qicf_exec_context *ctx,
                                               uint64_t *out_count);

void qicf_exec_vram_record_activation(struct qicf_exec_context *ctx, uint64_t node_id, float magnitude);
void qicf_exec_vram_prune_low_importance(struct qicf_exec_context *ctx, float cosine_threshold);
void qicf_exec_vram_high_density_sleep(struct qicf_exec_context *ctx, uint64_t node_id);
void qicf_exec_vram_wake(struct qicf_exec_context *ctx, uint64_t node_id);
float qicf_exec_vram_cosine_similarity(const struct qicf_exec_context *ctx,
                                        uint64_t node_id,
                                        int32_t prompt_x, int32_t prompt_y, int32_t prompt_z);
uint64_t qicf_exec_vram_pruned_bytes(const struct qicf_exec_context *ctx);
uint64_t qicf_exec_vram_sleep_count(const struct qicf_exec_context *ctx);

#endif