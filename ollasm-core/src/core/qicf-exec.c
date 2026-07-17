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
