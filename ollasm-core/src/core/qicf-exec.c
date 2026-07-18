#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE

#include "qicf-exec.h"
#include "qicf-format.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <errno.h>
#include <math.h>

struct thread_work {
    struct qicf_exec_context *ctx;
    uint32_t       shard_start;
    uint32_t       shard_end;
    int            thread_id;
    qicf_exec_shard_fn func;
    void          *userdata;
};

static void *thread_worker(void *arg) {
    struct thread_work *work = (struct thread_work *)arg;
    for (uint32_t i = work->shard_start; i < work->shard_end; i++) {
        if (work->ctx->shards[i].active) {
            work->func(work->ctx, &work->ctx->shards[i], work->thread_id, work->userdata);
        }
    }
    return NULL;
}

static void default_shard_process(struct qicf_exec_context *ctx,
                                   struct qicf_exec_shard *shard,
                                   int thread_id, void *userdata) {
    (void)ctx;
    (void)thread_id;
    (void)userdata;

    for (int i = 0; i < shard->node_count; i++) {
        uint64_t nid = shard->node_ids[i];
        size_t data_size = 0;
        void *data = qicf_exec_get_node_data(ctx, nid, &data_size);
        if (data && data_size > 0) {
            __asm__ volatile("" : : "r,m"(data) : "memory");
        }
    }
}

struct qicf_exec_context *qicf_exec_init(const char *file_path) {
    struct qicf_exec_context *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;

    ctx->qicf_ctx = qicf_init_from_file(file_path);
    if (!ctx->qicf_ctx) {
        free(ctx);
        return NULL;
    }

    ctx->file_path = strdup(file_path);
    ctx->num_threads = 1;
    ctx->num_shards = 0;
    ctx->num_tokens = 0;
    ctx->num_mmap_regions = 0;
    ctx->gpu_mem_used = 0;
    ctx->gpu_mem_total = 0;

    for (uint32_t i = 0; i < QICF_EXEC_VRAM_TRACK_NODES; i++) {
        ctx->vram_node_state[i] = QICF_VRAM_ACTIVE;
    }

    return ctx;
}

void qicf_exec_free(struct qicf_exec_context *ctx) {
    if (!ctx) return;

    for (int i = 0; i < ctx->num_mmap_regions; i++) {
        if (ctx->mmap_regions[i].addr &&
            ctx->mmap_regions[i].addr != MAP_FAILED) {
            munmap(ctx->mmap_regions[i].addr, ctx->mmap_regions[i].size);
        }
    }

    for (uint32_t i = 0; i < ctx->num_shards; i++) {
        free(ctx->shards[i].node_ids);
    }

    if (ctx->qicf_ctx) qicf_free(ctx->qicf_ctx);
    free(ctx->file_path);
    free(ctx);
}

bool qicf_exec_mmap_block(struct qicf_exec_context *ctx, uint64_t block_id) {
    if (ctx->num_mmap_regions >= QICF_EXEC_MAX_SHARDS) return false;

    uint64_t node_count = qicf_get_node_count(ctx->qicf_ctx);
    uint64_t total_blocks = qicf_get_block_count(ctx->qicf_ctx);
    if (node_count == 0 || block_id >= total_blocks) return false;

    uint64_t min_offset = (uint64_t)-1;
    uint64_t max_end = 0;
    for (uint64_t n = 0; n < node_count; n++) {
        struct qicf_node_info ninfo = qicf_get_node(ctx->qicf_ctx, n);
        if (ninfo.data_offset < min_offset) min_offset = ninfo.data_offset;
        uint64_t end = ninfo.data_offset + ninfo.data_size;
        if (end > max_end) max_end = end;
    }

    struct stat st;
    int fd = open(ctx->file_path, O_RDONLY);
    if (fd < 0) return false;
    if (fstat(fd, &st) < 0) { close(fd); return false; }
    if (st.st_size < (off_t)max_end) max_end = st.st_size;

    size_t map_size = max_end - min_offset;
    void *addr = mmap(NULL, map_size, PROT_READ,
                      MAP_PRIVATE, fd, (off_t)min_offset);
    if (addr == MAP_FAILED) { close(fd); return false; }

    struct qicf_mem_region *reg = &ctx->mmap_regions[ctx->num_mmap_regions++];
    reg->addr = addr;
    reg->size = map_size;
    reg->file_offset = min_offset;
    reg->mem_type = QICF_MEM_MAPPED;
    reg->fd = fd;
    reg->is_dirty = false;

    return true;
}

bool qicf_exec_munmap_block(struct qicf_exec_context *ctx, uint64_t block_id) {
    uint64_t total_blocks = qicf_get_block_count(ctx->qicf_ctx);
    if (block_id >= total_blocks) return false;

    struct qicf_block_info binfo = qicf_get_block(ctx->qicf_ctx, block_id);
    for (int i = 0; i < ctx->num_mmap_regions; i++) {
        if (ctx->mmap_regions[i].addr && ctx->mmap_regions[i].addr != MAP_FAILED &&
            ctx->mmap_regions[i].file_offset == (size_t)binfo.tag_hash) {
            break;
        }
    }

    if (ctx->num_mmap_regions > 0) {
        int last = ctx->num_mmap_regions - 1;
        if (ctx->mmap_regions[last].addr &&
            ctx->mmap_regions[last].addr != MAP_FAILED) {
            munmap(ctx->mmap_regions[last].addr, ctx->mmap_regions[last].size);
            ctx->mmap_regions[last].addr = NULL;
        }
        ctx->num_mmap_regions--;
        return true;
    }
    return false;
}

bool qicf_exec_decode_prompt(struct qicf_exec_context *ctx,
                              const int32_t *input_tokens,
                              uint64_t num_tokens) {
    if (num_tokens > QICF_EXEC_MAX_TOKENS) return false;

    memcpy(ctx->tokens, input_tokens, num_tokens * sizeof(int32_t));
    ctx->num_tokens = num_tokens;
    return true;
}

bool qicf_exec_duplicate_token(struct qicf_exec_context *ctx,
                                int32_t token,
                                uint32_t num_shards) {
    if (num_shards > QICF_EXEC_MAX_SHARDS) return false;
    if (num_shards == 0) return false;

    if (ctx->num_tokens >= QICF_EXEC_MAX_TOKENS) return false;
    ctx->tokens[ctx->num_tokens++] = token;

    return true;
}

bool qicf_exec_multi_threaded_run(struct qicf_exec_context *ctx) {
    uint32_t active_count = 0;
    for (uint32_t i = 0; i < ctx->num_shards; i++) {
        if (ctx->shards[i].active) active_count++;
    }
    if (active_count == 0) return false;

    for (uint32_t i = 0; i < ctx->num_shards; i++) {
        if (ctx->shards[i].active) {
            if (!qicf_exec_mmap_block(ctx, ctx->shards[i].block_id)) {
                return false;
            }
        }
    }

    return qicf_exec_parallel_for(ctx, ctx->num_shards, default_shard_process, NULL);
}

int qicf_exec_active_shard_count(const struct qicf_exec_context *ctx) {
    int count = 0;
    for (uint32_t i = 0; i < ctx->num_shards; i++) {
        if (ctx->shards[i].active) count++;
    }
    return count;
}

bool qicf_exec_activate_shard(struct qicf_exec_context *ctx, uint64_t block_id) {
    if (ctx->num_shards >= QICF_EXEC_MAX_SHARDS) return false;

    for (uint32_t i = 0; i < ctx->num_shards; i++) {
        if (ctx->shards[i].block_id == block_id) {
            ctx->shards[i].active = true;
            return true;
        }
    }

    uint32_t idx = ctx->num_shards++;
    struct qicf_exec_shard *shard = &ctx->shards[idx];
    shard->block_id = block_id;
    shard->active = true;
    shard->node_count = 0;
    shard->node_ids = NULL;

    struct qicf_block_info binfo = qicf_get_block(ctx->qicf_ctx, block_id);
    shard->coord_origin = binfo.min_coord;

    uint64_t total_nodes = qicf_get_node_count(ctx->qicf_ctx);
    shard->node_ids = malloc(total_nodes * sizeof(uint64_t));
    if (!shard->node_ids) return false;

    for (uint64_t n = 0; n < total_nodes; n++) {
        struct qicf_node_info ninfo = qicf_get_node(ctx->qicf_ctx, n);
        if (ninfo.coord.x >= binfo.min_coord.x &&
            ninfo.coord.x <= binfo.max_coord.x &&
            ninfo.coord.y >= binfo.min_coord.y &&
            ninfo.coord.y <= binfo.max_coord.y &&
            ninfo.coord.z >= binfo.min_coord.z &&
            ninfo.coord.z <= binfo.max_coord.z) {
            shard->node_ids[shard->node_count++] = n;
        }
    }

    return true;
}

void qicf_exec_deactivate_shard(struct qicf_exec_context *ctx, uint64_t block_id) {
    for (uint32_t i = 0; i < ctx->num_shards; i++) {
        if (ctx->shards[i].block_id == block_id) {
            ctx->shards[i].active = false;
            return;
        }
    }
}

bool qicf_exec_parallel_for(struct qicf_exec_context *ctx,
                             uint32_t num_shards,
                             qicf_exec_shard_fn func,
                             void *userdata) {
    if (num_shards == 0) return true;
    if (ctx->num_threads == 1) {
        for (uint32_t i = 0; i < num_shards; i++) {
            if (ctx->shards[i].active) {
                func(ctx, &ctx->shards[i], 0, userdata);
            }
        }
        return true;
    }

    uint32_t num_threads = ctx->num_threads;
    if (num_threads > num_shards) num_threads = num_shards;

    struct thread_work work[QICF_EXEC_MAX_THREADS];
    pthread_t threads[QICF_EXEC_MAX_THREADS];

    uint32_t shards_per_thread = num_shards / num_threads;
    uint32_t remainder = num_shards % num_threads;
    uint32_t start = 0;

    for (uint32_t t = 0; t < num_threads; t++) {
        uint32_t end = start + shards_per_thread + (t < remainder ? 1 : 0);
        work[t].ctx = ctx;
        work[t].shard_start = start;
        work[t].shard_end = end;
        work[t].thread_id = t;
        work[t].func = func;
        work[t].userdata = userdata;
        pthread_create(&threads[t], NULL, thread_worker, &work[t]);
        start = end;
    }

    for (uint32_t t = 0; t < num_threads; t++) {
        pthread_join(threads[t], NULL);
    }

    return true;
}

void *qicf_exec_get_node_data(const struct qicf_exec_context *ctx,
                               uint64_t node_id,
                               size_t *out_size) {
    struct qicf_node_info ninfo = qicf_get_node(ctx->qicf_ctx, node_id);

    for (int i = 0; i < ctx->num_mmap_regions; i++) {
        if (ctx->mmap_regions[i].addr == MAP_FAILED ||
            !ctx->mmap_regions[i].addr) continue;

        size_t region_end = ctx->mmap_regions[i].file_offset +
                            ctx->mmap_regions[i].size;
        if (ninfo.data_offset >= ctx->mmap_regions[i].file_offset &&
            ninfo.data_offset + ninfo.data_size <= region_end) {
            if (out_size) *out_size = ninfo.data_size;
            return (void *)((uint8_t *)ctx->mmap_regions[i].addr +
                           (ninfo.data_offset - ctx->mmap_regions[i].file_offset));
        }
    }

    if (out_size) *out_size = 0;
    return NULL;
}

static bool qicf_token_to_coord(const struct qicf_exec_context *ctx,
                                 int32_t token_id,
                                 struct qicf_coord *out_coord) {
    if (!ctx || !ctx->qicf_ctx || !out_coord) return false;
    uint64_t n_nodes = qicf_get_node_count(ctx->qicf_ctx);
    for (uint64_t n = 0; n < n_nodes; n++) {
        struct qicf_node_info ninfo = qicf_get_node(ctx->qicf_ctx, n);
        size_t data_size = 0;
        void *data = qicf_exec_get_node_data(ctx, n, &data_size);
        if (data && data_size >= sizeof(int32_t)) {
            const int32_t *vals = (const int32_t *)data;
            uint64_t count = data_size / sizeof(int32_t);
            for (uint64_t i = 0; i < count; i++) {
                if (vals[i] == token_id) {
                    out_coord->x = ninfo.coord.x;
                    out_coord->y = ninfo.coord.y;
                    out_coord->z = ninfo.coord.z;
                    return true;
                }
            }
        }
    }
    return false;
}

static float ray_node_intersection_distance(const struct qicf_exec_context *ctx,
                                             int32_t ray_origin_x, int32_t ray_origin_z,
                                             int32_t ray_dir_x, int32_t ray_dir_z,
                                             const struct qicf_node_info *node) {
    (void)ctx;
    float dx = (float)(node->coord.x - ray_origin_x);
    float dz = (float)(node->coord.z - ray_origin_z);
    float dot = dx * ray_dir_x + dz * ray_dir_z;
    if (dot < 0) return -1.0f;
    float len_sq = (float)(ray_dir_x * ray_dir_x + ray_dir_z * ray_dir_z);
    if (len_sq == 0) return -1.0f;
    float t = dot / len_sq;
    float closest_x = ray_origin_x + t * ray_dir_x;
    float closest_z = ray_origin_z + t * ray_dir_z;
    float dist_sq = (closest_x - node->coord.x) * (closest_x - node->coord.x) +
                    (closest_z - node->coord.z) * (closest_z - node->coord.z);
    return sqrtf(dist_sq);
}

static int32_t interpolate_token(int32_t left_token, int32_t right_token,
                                  float t, uint64_t step, uint64_t total_steps) {
    (void)t;
    float blend = (float)(step + 1) / (float)(total_steps + 1);
    int32_t result = (int32_t)((1.0f - blend) * left_token + blend * right_token);
    return result;
}

bool qicf_exec_set_sandwich_anchors(struct qicf_exec_context *ctx,
                                     int32_t left_anchor, int32_t right_anchor) {
    if (!ctx) return false;
    ctx->sandwich_left_anchor = left_anchor;
    ctx->sandwich_right_anchor = right_anchor;
    return true;
}

bool qicf_exec_set_masked_positions(struct qicf_exec_context *ctx,
                                     const int32_t *positions, uint64_t count) {
    if (!ctx || !positions) return false;
    if (count > QICF_EXEC_MAX_MASKED) return false;
    memcpy(ctx->masked_positions, positions, count * sizeof(int32_t));
    ctx->num_masked_positions = count;
    return true;
}

bool qicf_exec_sandwich_generate(struct qicf_exec_context *ctx,
                                  uint32_t num_middle_tokens) {
    if (!ctx || !ctx->qicf_ctx) return false;
    if (num_middle_tokens == 0 || num_middle_tokens > QICF_EXEC_MAX_TOKENS / 2) return false;

    uint64_t total_nodes = qicf_get_node_count(ctx->qicf_ctx);
    if (total_nodes == 0) return false;

    for (uint64_t i = 0; i < ctx->num_shards; i++) {
        if (ctx->shards[i].active) {
            if (!qicf_exec_mmap_block(ctx, ctx->shards[i].block_id))
                return false;
        }
    }

    struct qicf_coord left_coord, right_coord;
    bool has_left = qicf_token_to_coord(ctx, ctx->sandwich_left_anchor, &left_coord);
    bool has_right = qicf_token_to_coord(ctx, ctx->sandwich_right_anchor, &right_coord);
    if (!has_left || !has_right) {
        ctx->num_sandwich_output = 0;
        return false;
    }

    int32_t cast_dir_left_x = 1, cast_dir_left_z = 1;
    int32_t cast_dir_right_x = -1, cast_dir_right_z = -1;

    float glow_scores[QICF_EXEC_MAX_NODES_PER_SHARD];
    uint64_t glow_nodes[QICF_EXEC_MAX_NODES_PER_SHARD];
    uint64_t num_glow = 0;
    uint64_t max_glow = QICF_EXEC_MAX_NODES_PER_SHARD;
    if (max_glow > total_nodes) max_glow = total_nodes;

    for (uint64_t n = 0; n < total_nodes && num_glow < max_glow; n++) {
        struct qicf_node_info ninfo = qicf_get_node(ctx->qicf_ctx, n);

        float dist_left = ray_node_intersection_distance(ctx,
            left_coord.x, left_coord.z, cast_dir_left_x, cast_dir_left_z, &ninfo);
        float dist_right = ray_node_intersection_distance(ctx,
            right_coord.x, right_coord.z, cast_dir_right_x, cast_dir_right_z, &ninfo);

        if (dist_left >= 0 && dist_right >= 0) {
            float combined = dist_left + dist_right;
            if (combined > 0) {
                glow_scores[num_glow] = 1.0f / (combined + 1.0f);
                glow_nodes[num_glow] = n;
                num_glow++;
            }
        }
    }

    for (uint64_t i = 0; i < num_glow; i++) {
        for (uint64_t j = i + 1; j < num_glow; j++) {
            if (glow_scores[j] > glow_scores[i]) {
                float fs = glow_scores[i]; glow_scores[i] = glow_scores[j]; glow_scores[j] = fs;
                uint64_t fn = glow_nodes[i]; glow_nodes[i] = glow_nodes[j]; glow_nodes[j] = fn;
            }
        }
    }

    if (num_glow == 0) {
        ctx->num_sandwich_output = 0;
        return false;
    }

    ctx->num_sandwich_output = num_middle_tokens + 2;
    ctx->sandwich_output[0] = ctx->sandwich_left_anchor;

    uint64_t active_glow = num_glow < 8 ? num_glow : 8;

    for (uint32_t i = 0; i < num_middle_tokens; i++) {
        float t = (float)(i + 1) / (float)(num_middle_tokens + 1);
        int32_t interpolated = interpolate_token(
            ctx->sandwich_left_anchor, ctx->sandwich_right_anchor, t, i, num_middle_tokens);

        int32_t glow_influence = 0;
        int glow_count = 0;
        for (uint64_t g = 0; g < active_glow; g++) {
            size_t data_size = 0;
            void *data = qicf_exec_get_node_data(ctx, glow_nodes[g], &data_size);
            if (data && data_size >= sizeof(int32_t)) {
                const int32_t *vals = (const int32_t *)data;
                uint64_t idx = (i * (uint64_t)g) % (data_size / sizeof(int32_t));
                glow_influence += vals[idx];
                glow_count++;
            }
        }

        if (glow_count > 0) {
            int32_t glow_avg = glow_influence / glow_count;
            interpolated = (interpolated + glow_avg) / 2;
        }

        ctx->sandwich_output[i + 1] = interpolated;
    }

    ctx->sandwich_output[num_middle_tokens + 1] = ctx->sandwich_right_anchor;

    for (uint64_t i = 0; i < ctx->num_mmap_regions; i++) {
        if (ctx->mmap_regions[i].addr && ctx->mmap_regions[i].addr != MAP_FAILED) {
            munmap(ctx->mmap_regions[i].addr, ctx->mmap_regions[i].size);
        }
    }
    ctx->num_mmap_regions = 0;

    return true;
}

const int32_t *qicf_exec_get_sandwich_output(const struct qicf_exec_context *ctx,
                                               uint64_t *out_count) {
    if (!ctx || !out_count) return NULL;
    *out_count = ctx->num_sandwich_output;
    if (ctx->num_sandwich_output == 0) return NULL;
    return ctx->sandwich_output;
}

void qicf_exec_vram_record_activation(struct qicf_exec_context *ctx,
                                       uint64_t node_id, float magnitude) {
    if (!ctx) return;
    if (node_id >= QICF_EXEC_VRAM_TRACK_NODES) return;
    ctx->vram_activation_freq[node_id]++;
    ctx->vram_activation_magnitude[node_id] += magnitude;
    ctx->vram_total_runs++;
}

float qicf_exec_vram_cosine_similarity(const struct qicf_exec_context *ctx,
                                        uint64_t node_id,
                                        int32_t prompt_x, int32_t prompt_y, int32_t prompt_z) {
    if (!ctx || !ctx->qicf_ctx) return 0.0f;
    uint64_t n_nodes = qicf_get_node_count(ctx->qicf_ctx);
    if (node_id >= n_nodes) return 0.0f;

    struct qicf_node_info ninfo = qicf_get_node(ctx->qicf_ctx, node_id);
    float dot = (float)(ninfo.coord.x * prompt_x + ninfo.coord.y * prompt_y + ninfo.coord.z * prompt_z);
    float norm_a = sqrtf((float)(ninfo.coord.x * ninfo.coord.x +
                                  ninfo.coord.y * ninfo.coord.y +
                                  ninfo.coord.z * ninfo.coord.z));
    float norm_b = sqrtf((float)(prompt_x * prompt_x + prompt_y * prompt_y + prompt_z * prompt_z));
    if (norm_a == 0 || norm_b == 0) return 0.0f;
    return dot / (norm_a * norm_b);
}

void qicf_exec_vram_prune_low_importance(struct qicf_exec_context *ctx,
                                          float cosine_threshold) {
    if (!ctx || !ctx->qicf_ctx) return;

    uint64_t n_nodes = qicf_get_node_count(ctx->qicf_ctx);
    uint64_t tracked = n_nodes < QICF_EXEC_VRAM_TRACK_NODES ? n_nodes : QICF_EXEC_VRAM_TRACK_NODES;

    uint64_t avg_run = ctx->vram_total_runs > 0 ? ctx->vram_total_runs : 1;

    for (uint64_t i = 0; i < tracked; i++) {
        if (ctx->vram_node_state[i] == QICF_VRAM_EVICTED) continue;

        float freq_ratio = (float)ctx->vram_activation_freq[i] / (float)avg_run;
        float avg_mag = ctx->vram_activation_freq[i] > 0
            ? ctx->vram_activation_magnitude[i] / (float)ctx->vram_activation_freq[i]
            : 0.0f;

        float importance = freq_ratio * 0.4f + avg_mag * 0.3f;

        struct qicf_node_info ninfo = qicf_get_node(ctx->qicf_ctx, i);
        float coord_norm = sqrtf((float)(ninfo.coord.x * ninfo.coord.x +
                                          ninfo.coord.y * ninfo.coord.y +
                                          ninfo.coord.z * ninfo.coord.z));
        float coord_mag = coord_norm / 1000.0f;
        if (coord_mag > 1.0f) coord_mag = 1.0f;
        importance += coord_mag * 0.3f;

        if (importance < cosine_threshold) {
            if (ctx->vram_node_state[i] == QICF_VRAM_ACTIVE) {
                qicf_exec_vram_high_density_sleep(ctx, i);
            }
        }
    }
}

void qicf_exec_vram_high_density_sleep(struct qicf_exec_context *ctx,
                                        uint64_t node_id) {
    if (!ctx || !ctx->qicf_ctx) return;
    if (node_id >= QICF_EXEC_VRAM_TRACK_NODES) return;
    if (ctx->vram_node_state[node_id] == QICF_VRAM_EVICTED) return;

    struct qicf_node_entry *entry = NULL;
    if (node_id < ctx->qicf_ctx->n_nodes) {
        entry = &ctx->qicf_ctx->nodes[node_id];
    }

    ctx->vram_node_state[node_id] = QICF_VRAM_SLEEP;
    ctx->vram_sleep_count++;

    if (entry && entry->data && entry->data_capacity > 64) {
        size_t essential_size = entry->data_capacity / 4;
        if (essential_size < 64) essential_size = 64;
        void *compacted = malloc(essential_size);
        if (compacted) {
            memcpy(compacted, entry->data, essential_size);
            size_t freed = entry->data_capacity - essential_size;
            ctx->vram_pruned_bytes += freed;
            free(entry->data);
            entry->data = compacted;
            entry->data_capacity = essential_size;
            entry->info.data_size = essential_size;
        }
    }
}

void qicf_exec_vram_wake(struct qicf_exec_context *ctx, uint64_t node_id) {
    if (!ctx) return;
    if (node_id >= QICF_EXEC_VRAM_TRACK_NODES) return;
    if (ctx->vram_node_state[node_id] == QICF_VRAM_EVICTED) return;
    ctx->vram_node_state[node_id] = QICF_VRAM_ACTIVE;
}

uint64_t qicf_exec_vram_pruned_bytes(const struct qicf_exec_context *ctx) {
    return ctx ? ctx->vram_pruned_bytes : 0;
}

uint64_t qicf_exec_vram_sleep_count(const struct qicf_exec_context *ctx) {
    return ctx ? ctx->vram_sleep_count : 0;
}
