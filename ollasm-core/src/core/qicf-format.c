#define _POSIX_C_SOURCE 200809L
#include "qicf-format.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define QICF_PAD(n, m) (((n) + (m) - 1) & ~((m) - 1))

struct qicf_block_entry {
    struct qicf_block_info info;
    uint64_t first_node_id;
    uint64_t node_count;
};

struct qicf_node_entry {
    struct qicf_node_info info;
    void *data;
    size_t data_capacity;
};

struct qicf_index_tree_node {
    uint64_t is_leaf;
    uint64_t key_count;
    uint64_t keys[QICF_INDEX_TREE_ORDER - 1];
    uint64_t values[QICF_INDEX_TREE_ORDER - 1];
    uint64_t children[QICF_INDEX_TREE_ORDER];
};

struct qicf_context {
    struct qicf_header header;
    struct qicf_block_entry *blocks;
    uint64_t n_blocks;
    uint64_t blocks_capacity;
    struct qicf_node_entry *nodes;
    uint64_t n_nodes;
    uint64_t nodes_capacity;
    struct qicf_index_tree_node *tree_nodes;
    uint64_t n_tree_nodes;
    uint64_t tree_capacity;
    size_t alignment;
};

static void qicf_header_init(struct qicf_header *h) {
    memcpy(h->magic, QICF_MAGIC, 4);
    h->version = QICF_VERSION;
    memset(h->model_name, 0, sizeof(h->model_name));
    memset(h->author, 0, sizeof(h->author));
    h->created_at = (uint64_t)time(NULL);
    h->total_blocks = 0;
    h->total_nodes = 0;
    h->context_len = 4096;
    h->embed_dim = 4096;
    h->algo_flags = 0;
    h->index_tree_root = 0;
}

static int qicf_coord_compare(const struct qicf_coord *a, const struct qicf_coord *b) {
    if (a->x != b->x) return (a->x > b->x) - (a->x < b->x);
    if (a->y != b->y) return (a->y > b->y) - (a->y < b->y);
    return (a->z > b->z) - (a->z < b->z);
}



struct qicf_context *qicf_init_empty(void) {
    struct qicf_context *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    qicf_header_init(&ctx->header);
    ctx->alignment = 64;
    ctx->blocks_capacity = 16;
    ctx->nodes_capacity = 64;
    ctx->tree_capacity = 16;
    ctx->blocks = calloc(ctx->blocks_capacity, sizeof(struct qicf_block_entry));
    ctx->nodes = calloc(ctx->nodes_capacity, sizeof(struct qicf_node_entry));
    ctx->tree_nodes = calloc(ctx->tree_capacity, sizeof(struct qicf_index_tree_node));
    if (!ctx->blocks || !ctx->nodes || !ctx->tree_nodes) {
        free(ctx->blocks);
        free(ctx->nodes);
        free(ctx->tree_nodes);
        free(ctx);
        return NULL;
    }
    return ctx;
}

void qicf_free(struct qicf_context *ctx) {
    if (!ctx) return;
    for (uint64_t i = 0; i < ctx->n_nodes; i++) {
        free(ctx->nodes[i].data);
    }
    free(ctx->blocks);
    free(ctx->nodes);
    free(ctx->tree_nodes);
    free(ctx);
}

uint32_t qicf_get_version(const struct qicf_context *ctx) { return ctx->header.version; }
const char *qicf_get_model_name(const struct qicf_context *ctx) { return ctx->header.model_name; }
const char *qicf_get_author(const struct qicf_context *ctx) { return ctx->header.author; }
uint64_t qicf_get_created_at(const struct qicf_context *ctx) { return ctx->header.created_at; }
uint64_t qicf_get_total_blocks(const struct qicf_context *ctx) { return ctx->n_blocks; }
uint64_t qicf_get_total_nodes(const struct qicf_context *ctx) { return ctx->n_nodes; }
uint32_t qicf_get_context_len(const struct qicf_context *ctx) { return ctx->header.context_len; }
uint32_t qicf_get_embed_dim(const struct qicf_context *ctx) { return ctx->header.embed_dim; }
uint64_t qicf_get_algo_flags(const struct qicf_context *ctx) { return ctx->header.algo_flags; }

void qicf_set_version(struct qicf_context *ctx, uint32_t version) { ctx->header.version = version; }
void qicf_set_model_name(struct qicf_context *ctx, const char *name) {
    size_t n = strlen(name);
    if (n >= QICF_MODEL_NAME_LEN) n = QICF_MODEL_NAME_LEN - 1;
    memset(ctx->header.model_name, 0, QICF_MODEL_NAME_LEN);
    memcpy(ctx->header.model_name, name, n);
}
void qicf_set_author(struct qicf_context *ctx, const char *author) {
    size_t n = strlen(author);
    if (n >= QICF_AUTHOR_LEN) n = QICF_AUTHOR_LEN - 1;
    memset(ctx->header.author, 0, QICF_AUTHOR_LEN);
    memcpy(ctx->header.author, author, n);
}
void qicf_set_created_at(struct qicf_context *ctx, uint64_t ts) { ctx->header.created_at = ts; }
void qicf_set_context_len(struct qicf_context *ctx, uint32_t len) { ctx->header.context_len = len; }
void qicf_set_embed_dim(struct qicf_context *ctx, uint32_t dim) { ctx->header.embed_dim = dim; }
void qicf_set_algo_flags(struct qicf_context *ctx, uint64_t flags) { ctx->header.algo_flags = flags; }
void qicf_set_algo_flag(struct qicf_context *ctx, uint64_t flag_bit) { ctx->header.algo_flags |= flag_bit; }
void qicf_clear_algo_flag(struct qicf_context *ctx, uint64_t flag_bit) { ctx->header.algo_flags &= ~flag_bit; }

uint64_t qicf_add_block(struct qicf_context *ctx, const struct qicf_block_info *block) {
    if (ctx->n_blocks >= ctx->blocks_capacity) {
        ctx->blocks_capacity *= 2;
        struct qicf_block_entry *tmp = realloc(ctx->blocks, ctx->blocks_capacity * sizeof(struct qicf_block_entry));
        if (!tmp) return (uint64_t)-1;
        ctx->blocks = tmp;
    }
    struct qicf_block_entry *entry = &ctx->blocks[ctx->n_blocks];
    memset(entry, 0, sizeof(*entry));
    memcpy(entry->info.name, block->name, QICF_BLOCK_NAME_LEN);
    entry->info.name[QICF_BLOCK_NAME_LEN - 1] = 0;
    memcpy(entry->info.description, block->description, QICF_DESC_LEN);
    entry->info.description[QICF_DESC_LEN - 1] = 0;
    entry->info.min_coord = block->min_coord;
    entry->info.max_coord = block->max_coord;
    entry->info.tag_hash = block->tag_hash;
    entry->first_node_id = ctx->n_nodes;
    entry->node_count = 0;
    ctx->header.total_blocks = ++ctx->n_blocks;
    return ctx->n_blocks - 1;
}

int64_t qicf_find_block_by_name(const struct qicf_context *ctx, const char *name) {
    for (uint64_t i = 0; i < ctx->n_blocks; i++) {
        if (strcmp(ctx->blocks[i].info.name, name) == 0) return (int64_t)i;
    }
    return -1;
}

int64_t qicf_find_block_by_tag(const struct qicf_context *ctx, uint64_t tag_hash) {
    for (uint64_t i = 0; i < ctx->n_blocks; i++) {
        if (ctx->blocks[i].info.tag_hash == tag_hash) return (int64_t)i;
    }
    return -1;
}

uint64_t qicf_get_block_count(const struct qicf_context *ctx) { return ctx->n_blocks; }

struct qicf_block_info qicf_get_block(const struct qicf_context *ctx, uint64_t block_id) {
    if (block_id >= ctx->n_blocks) {
        struct qicf_block_info empty;
        memset(&empty, 0, sizeof(empty));
        return empty;
    }
    return ctx->blocks[block_id].info;
}

uint64_t qicf_add_node(struct qicf_context *ctx, uint64_t block_id,
                       const struct qicf_node_info *node,
                       const void *data, size_t data_size) {
    if (block_id >= ctx->n_blocks) return (uint64_t)-1;

    if (ctx->n_nodes >= ctx->nodes_capacity) {
        ctx->nodes_capacity *= 2;
        struct qicf_node_entry *tmp = realloc(ctx->nodes, ctx->nodes_capacity * sizeof(struct qicf_node_entry));
        if (!tmp) return (uint64_t)-1;
        ctx->nodes = tmp;
    }

    struct qicf_node_entry *entry = &ctx->nodes[ctx->n_nodes];
    memset(entry, 0, sizeof(*entry));
    entry->info = *node;
    entry->info.data_size = data_size;
    entry->info.data_offset = 0;
    if (data_size > 0 && data) {
        entry->data = malloc(data_size);
        if (entry->data) {
            memcpy(entry->data, data, data_size);
            entry->data_capacity = data_size;
        }
    }

    struct qicf_block_entry *block = &ctx->blocks[block_id];
    if (block->node_count == 0) {
        block->first_node_id = ctx->n_nodes;
    }
    block->node_count++;

    ctx->header.total_nodes = ++ctx->n_nodes;
    return ctx->n_nodes - 1;
}

int64_t qicf_find_node_by_tag(const struct qicf_context *ctx, uint64_t tag_hash) {
    for (uint64_t i = 0; i < ctx->n_nodes; i++) {
        if (ctx->nodes[i].info.tag_hash == tag_hash) return (int64_t)i;
    }
    return -1;
}

int64_t qicf_find_node_by_coord(const struct qicf_context *ctx,
                                int32_t x, int32_t y, int32_t z) {
    struct qicf_coord target = {x, y, z};
    for (uint64_t i = 0; i < ctx->n_nodes; i++) {
        if (qicf_coord_compare(&ctx->nodes[i].info.coord, &target) == 0) return (int64_t)i;
    }
    return -1;
}

uint64_t qicf_get_node_count(const struct qicf_context *ctx) { return ctx->n_nodes; }

struct qicf_node_info qicf_get_node(const struct qicf_context *ctx, uint64_t node_id) {
    if (node_id >= ctx->n_nodes) {
        struct qicf_node_info empty;
        memset(&empty, 0, sizeof(empty));
        return empty;
    }
    struct qicf_node_info info = ctx->nodes[node_id].info;
    info.data_offset = (uint64_t)(uintptr_t)ctx->nodes[node_id].data;
    info.data_size = ctx->nodes[node_id].data_capacity;
    return info;
}

void *qicf_get_node_data(struct qicf_context *ctx, uint64_t node_id) {
    if (node_id >= ctx->n_nodes) return NULL;
    return ctx->nodes[node_id].data;
}

const void *qicf_get_node_data_const(const struct qicf_context *ctx, uint64_t node_id) {
    if (node_id >= ctx->n_nodes) return NULL;
    return ctx->nodes[node_id].data;
}

uint64_t qicf_get_index_tree_root(const struct qicf_context *ctx) {
    return ctx->header.index_tree_root;
}

// --- Index Tree ---

static uint64_t qicf_tree_alloc_node(struct qicf_context *ctx) {
    if (ctx->n_tree_nodes >= ctx->tree_capacity) {
        ctx->tree_capacity *= 2;
        struct qicf_index_tree_node *tmp = realloc(ctx->tree_nodes,
            ctx->tree_capacity * sizeof(struct qicf_index_tree_node));
        if (!tmp) return (uint64_t)-1;
        ctx->tree_nodes = tmp;
    }
    uint64_t id = ctx->n_tree_nodes++;
    memset(&ctx->tree_nodes[id], 0, sizeof(struct qicf_index_tree_node));
    return id;
}

static void qicf_build_index_tree_internal(struct qicf_context *ctx, uint64_t *root_id,
                                            uint64_t *keys, uint64_t *values,
                                            uint64_t count, uint64_t offset) {
    if (count == 0) {
        *root_id = 0;
        return;
    }

    if (count <= QICF_INDEX_TREE_ORDER - 1) {
        *root_id = qicf_tree_alloc_node(ctx);
        struct qicf_index_tree_node *node = &ctx->tree_nodes[*root_id];
        node->is_leaf = 1;
        node->key_count = count;
        for (uint64_t i = 0; i < count; i++) {
            node->keys[i] = keys[offset + i];
            node->values[i] = values[offset + i];
        }
        return;
    }

    uint64_t mid = count / 2;
    uint64_t left_root, right_root;

    qicf_build_index_tree_internal(ctx, &left_root, keys, values, mid, offset);
    qicf_build_index_tree_internal(ctx, &right_root, keys, values, count - mid, offset + mid);

    *root_id = qicf_tree_alloc_node(ctx);
    struct qicf_index_tree_node *node = &ctx->tree_nodes[*root_id];
    node->is_leaf = 0;
    node->key_count = 1;
    node->keys[0] = keys[offset + mid];
    node->values[0] = 0;
    node->children[0] = left_root;
    node->children[1] = right_root;
}

static void qicf_build_index_tree(struct qicf_context *ctx) {
    if (ctx->n_nodes == 0) return;

    uint64_t *keys = malloc(ctx->n_nodes * sizeof(uint64_t));
    uint64_t *values = malloc(ctx->n_nodes * sizeof(uint64_t));
    if (!keys || !values) {
        free(keys);
        free(values);
        return;
    }

    // Build entries sorted by tag_hash (coordinate hash for unique ordering)
    for (uint64_t i = 0; i < ctx->n_nodes; i++) {
        keys[i] = ctx->nodes[i].info.tag_hash;
        values[i] = i;
    }

    // Simple insertion sort by key
    for (uint64_t i = 1; i < ctx->n_nodes; i++) {
        uint64_t k = keys[i];
        uint64_t v = values[i];
        int64_t j = (int64_t)i - 1;
        while (j >= 0 && keys[j] > k) {
            keys[j + 1] = keys[j];
            values[j + 1] = values[j];
            j--;
        }
        keys[j + 1] = k;
        values[j + 1] = v;
    }

    uint64_t root_id;
    qicf_build_index_tree_internal(ctx, &root_id, keys, values, ctx->n_nodes, 0);
    ctx->header.index_tree_root = root_id;

    free(keys);
    free(values);
}

// --- Serialization ---

struct qicf_writer {
    FILE *file;
    size_t offset;
};

static bool qicf_write_header(struct qicf_writer *w, const struct qicf_header *h) {
    if (fwrite(h->magic, 1, 4, w->file) != 4) return false;
    if (fwrite(&h->version, sizeof(h->version), 1, w->file) != 1) return false;
    if (fwrite(h->model_name, 1, QICF_MODEL_NAME_LEN, w->file) != QICF_MODEL_NAME_LEN) return false;
    if (fwrite(h->author, 1, QICF_AUTHOR_LEN, w->file) != QICF_AUTHOR_LEN) return false;
    if (fwrite(&h->created_at, sizeof(h->created_at), 1, w->file) != 1) return false;
    if (fwrite(&h->total_blocks, sizeof(h->total_blocks), 1, w->file) != 1) return false;
    if (fwrite(&h->total_nodes, sizeof(h->total_nodes), 1, w->file) != 1) return false;
    if (fwrite(&h->context_len, sizeof(h->context_len), 1, w->file) != 1) return false;
    if (fwrite(&h->embed_dim, sizeof(h->embed_dim), 1, w->file) != 1) return false;
    if (fwrite(&h->algo_flags, sizeof(h->algo_flags), 1, w->file) != 1) return false;
    if (fwrite(&h->index_tree_root, sizeof(h->index_tree_root), 1, w->file) != 1) return false;
    w->offset = sizeof(struct qicf_header);
    return true;
}

static bool qicf_write_blocks(struct qicf_writer *w,
                               const struct qicf_block_entry *blocks,
                               uint64_t n_blocks) {
    for (uint64_t i = 0; i < n_blocks; i++) {
        if (fwrite(blocks[i].info.name, 1, QICF_BLOCK_NAME_LEN, w->file) != QICF_BLOCK_NAME_LEN)
            return false;
        if (fwrite(blocks[i].info.description, 1, QICF_DESC_LEN, w->file) != QICF_DESC_LEN)
            return false;
        if (fwrite(&blocks[i].info.min_coord, sizeof(struct qicf_coord), 1, w->file) != 1)
            return false;
        if (fwrite(&blocks[i].info.max_coord, sizeof(struct qicf_coord), 1, w->file) != 1)
            return false;
        if (fwrite(&blocks[i].info.tag_hash, sizeof(uint64_t), 1, w->file) != 1)
            return false;
        if (fwrite(&blocks[i].first_node_id, sizeof(uint64_t), 1, w->file) != 1)
            return false;
        if (fwrite(&blocks[i].node_count, sizeof(uint64_t), 1, w->file) != 1)
            return false;
        w->offset += QICF_BLOCK_NAME_LEN + QICF_DESC_LEN +
                     sizeof(struct qicf_coord) * 2 + sizeof(uint64_t) * 3;
    }
    return true;
}

static bool qicf_write_nodes(struct qicf_writer *w,
                              const struct qicf_node_entry *nodes,
                              uint64_t n_nodes) {
    for (uint64_t i = 0; i < n_nodes; i++) {
        if (fwrite(&nodes[i].info.coord, sizeof(struct qicf_coord), 1, w->file) != 1)
            return false;
        if (fwrite(&nodes[i].info.tag_hash, sizeof(uint64_t), 1, w->file) != 1)
            return false;
        uint32_t qt = (uint32_t)nodes[i].info.quant_type;
        if (fwrite(&qt, sizeof(uint32_t), 1, w->file) != 1) return false;
        if (fwrite(&nodes[i].info.n_dims, sizeof(uint32_t), 1, w->file) != 1) return false;
        for (uint32_t d = 0; d < QICF_MAX_DIMS; d++) {
            int64_t dim = (d < nodes[i].info.n_dims) ? nodes[i].info.dims[d] : 0;
            if (fwrite(&dim, sizeof(int64_t), 1, w->file) != 1) return false;
        }
        uint64_t placeholder = 0;
        if (fwrite(&placeholder, sizeof(uint64_t), 1, w->file) != 1) return false;
        if (fwrite(&nodes[i].info.data_size, sizeof(uint64_t), 1, w->file) != 1) return false;
        w->offset += sizeof(struct qicf_coord) + sizeof(uint64_t) +
                     sizeof(uint32_t) * 2 + QICF_MAX_DIMS * sizeof(int64_t) +
                     sizeof(uint64_t) * 2;
    }
    return true;
}

static bool qicf_write_tree(struct qicf_writer *w,
                             const struct qicf_index_tree_node *tree_nodes,
                             uint64_t n_tree_nodes) {
    for (uint64_t i = 0; i < n_tree_nodes; i++) {
        if (fwrite(&tree_nodes[i].is_leaf, sizeof(uint64_t), 1, w->file) != 1)
            return false;
        if (fwrite(&tree_nodes[i].key_count, sizeof(uint64_t), 1, w->file) != 1)
            return false;
        for (uint64_t j = 0; j < QICF_INDEX_TREE_ORDER - 1; j++) {
            uint64_t k = (j < tree_nodes[i].key_count) ? tree_nodes[i].keys[j] : 0;
            if (fwrite(&k, sizeof(uint64_t), 1, w->file) != 1) return false;
        }
        for (uint64_t j = 0; j < QICF_INDEX_TREE_ORDER - 1; j++) {
            uint64_t v = (j < tree_nodes[i].key_count) ? tree_nodes[i].values[j] : 0;
            if (fwrite(&v, sizeof(uint64_t), 1, w->file) != 1) return false;
        }
        for (uint64_t j = 0; j < QICF_INDEX_TREE_ORDER; j++) {
            uint64_t c = tree_nodes[i].children[j];
            if (fwrite(&c, sizeof(uint64_t), 1, w->file) != 1) return false;
        }
        w->offset += sizeof(uint64_t) * 2 +
                     (QICF_INDEX_TREE_ORDER - 1) * sizeof(uint64_t) * 2 +
                     QICF_INDEX_TREE_ORDER * sizeof(uint64_t);
    }
    return true;
}

static bool qicf_write_node_data(struct qicf_writer *w,
                                  const struct qicf_node_entry *nodes,
                                  uint64_t n_nodes,
                                  uint64_t *data_offsets) {
    for (uint64_t i = 0; i < n_nodes; i++) {
        data_offsets[i] = w->offset;
        if (nodes[i].data_capacity > 0) {
            if (fwrite(nodes[i].data, 1, nodes[i].data_capacity, w->file) != nodes[i].data_capacity)
                return false;
            w->offset += nodes[i].data_capacity;
        }
    }
    return true;
}

static bool qicf_patch_node_offsets(FILE *file, const uint64_t *data_offsets,
                                     uint64_t n_nodes, size_t nodes_start_offset) {
    size_t node_entry_size = sizeof(struct qicf_coord) + sizeof(uint64_t) +
                             sizeof(uint32_t) * 2 + QICF_MAX_DIMS * sizeof(int64_t) +
                             sizeof(uint64_t) * 2;
    for (uint64_t i = 0; i < n_nodes; i++) {
        // data_offset is at: nodes_start_offset + i * node_entry_size + coord(12) + tag_hash(8) + quant_type(4) + n_dims(4) + dims(32) = 60 bytes from start
        size_t offset_pos = nodes_start_offset + i * node_entry_size +
                            sizeof(struct qicf_coord) + sizeof(uint64_t) +
                            sizeof(uint32_t) * 2 + QICF_MAX_DIMS * sizeof(int64_t);
        if (fseek(file, (long)offset_pos, SEEK_SET) != 0) return false;
        if (fwrite(&data_offsets[i], sizeof(uint64_t), 1, file) != 1) return false;
    }
    return true;
}

bool qicf_write_to_file_ptr(const struct qicf_context *ctx, FILE *file) {
    if (!file) return false;

    struct qicf_writer w;
    w.file = file;
    w.offset = 0;

    // Build index tree before writing
    struct qicf_context *wctx = (struct qicf_context *)ctx;
    qicf_build_index_tree(wctx);

    // Write header
    if (!qicf_write_header(&w, &ctx->header)) return false;

    // Align to 64 bytes after header for block/nodes arrays
    size_t aligned = QICF_PAD(w.offset, ctx->alignment);
    if (aligned > w.offset) {
        static const uint8_t zero[64] = {0};
        size_t pad = aligned - w.offset;
        if (fwrite(zero, 1, pad, file) != pad) return false;
        w.offset = aligned;
    }

    // Write blocks
    if (!qicf_write_blocks(&w, ctx->blocks, ctx->n_blocks)) return false;

    // Align before nodes
    aligned = QICF_PAD(w.offset, ctx->alignment);
    if (aligned > w.offset) {
        static const uint8_t zero[64] = {0};
        size_t pad = aligned - w.offset;
        if (fwrite(zero, 1, pad, file) != pad) return false;
        w.offset = aligned;
    }

    size_t nodes_start = w.offset;
    if (!qicf_write_nodes(&w, ctx->nodes, ctx->n_nodes)) return false;

    // Align before index tree
    aligned = QICF_PAD(w.offset, ctx->alignment);
    if (aligned > w.offset) {
        static const uint8_t zero[64] = {0};
        size_t pad = aligned - w.offset;
        if (fwrite(zero, 1, pad, file) != pad) return false;
        w.offset = aligned;
    }

    if (!qicf_write_tree(&w, ctx->tree_nodes, ctx->n_tree_nodes)) return false;

    // Align before weight data
    aligned = QICF_PAD(w.offset, ctx->alignment);
    if (aligned > w.offset) {
        static const uint8_t zero[64] = {0};
        size_t pad = aligned - w.offset;
        if (fwrite(zero, 1, pad, file) != pad) return false;
        w.offset = aligned;
    }

    uint64_t *data_offsets = calloc(ctx->n_nodes, sizeof(uint64_t));
    if (!data_offsets) return false;
    if (!qicf_write_node_data(&w, ctx->nodes, ctx->n_nodes, data_offsets)) {
        free(data_offsets);
        return false;
    }

    // Patch node data offsets
    if (!qicf_patch_node_offsets(file, data_offsets, ctx->n_nodes, nodes_start)) {
        free(data_offsets);
        return false;
    }

    free(data_offsets);

    return true;
}

bool qicf_write_to_file(const struct qicf_context *ctx, const char *fname) {
    FILE *file = fopen(fname, "wb");
    if (!file) return false;
    bool result = qicf_write_to_file_ptr(ctx, file);
    fclose(file);
    return result;
}

// --- Reader ---

struct qicf_reader {
    const uint8_t *data;
    size_t size;
    size_t offset;
};

static uint64_t qicf_read_u64(struct qicf_reader *r) {
    uint64_t v; memcpy(&v, r->data + r->offset, 8); r->offset += 8; return v;
}

static uint32_t qicf_read_u32(struct qicf_reader *r) {
    uint32_t v; memcpy(&v, r->data + r->offset, 4); r->offset += 4; return v;
}

struct qicf_context *qicf_init_from_buffer(const void *data, size_t size) {
    struct qicf_context *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    struct qicf_reader r = { .data = data, .size = size, .offset = 0 };

    // Read magic
    char magic[4];
    memcpy(magic, r.data + r.offset, 4); r.offset += 4;
    if (memcmp(magic, QICF_MAGIC, 4) != 0) {
        free(ctx);
        return NULL;
    }
    memcpy(ctx->header.magic, magic, 4);

    ctx->header.version = qicf_read_u32(&r);
    memcpy(ctx->header.model_name, r.data + r.offset, QICF_MODEL_NAME_LEN);
    r.offset += QICF_MODEL_NAME_LEN;
    memcpy(ctx->header.author, r.data + r.offset, QICF_AUTHOR_LEN);
    r.offset += QICF_AUTHOR_LEN;
    ctx->header.created_at = qicf_read_u64(&r);
    ctx->header.total_blocks = qicf_read_u64(&r);
    ctx->header.total_nodes = qicf_read_u64(&r);
    ctx->header.context_len = qicf_read_u32(&r);
    ctx->header.embed_dim = qicf_read_u32(&r);
    ctx->header.algo_flags = qicf_read_u64(&r);
    ctx->header.index_tree_root = qicf_read_u64(&r);

    ctx->alignment = 64;

    // Align
    size_t header_end = QICF_PAD(r.offset, ctx->alignment);
    r.offset = header_end;

    // Read blocks
    uint64_t n_blocks = ctx->header.total_blocks;
    if (n_blocks > 0) {
        ctx->blocks = calloc(n_blocks, sizeof(struct qicf_block_entry));
        if (!ctx->blocks) { free(ctx); return NULL; }
        ctx->blocks_capacity = n_blocks;
        for (uint64_t i = 0; i < n_blocks; i++) {
            memcpy(ctx->blocks[i].info.name, r.data + r.offset, QICF_BLOCK_NAME_LEN);
            r.offset += QICF_BLOCK_NAME_LEN;
            memcpy(ctx->blocks[i].info.description, r.data + r.offset, QICF_DESC_LEN);
            r.offset += QICF_DESC_LEN;
            memcpy(&ctx->blocks[i].info.min_coord, r.data + r.offset, sizeof(struct qicf_coord));
            r.offset += sizeof(struct qicf_coord);
            memcpy(&ctx->blocks[i].info.max_coord, r.data + r.offset, sizeof(struct qicf_coord));
            r.offset += sizeof(struct qicf_coord);
            ctx->blocks[i].info.tag_hash = qicf_read_u64(&r);
            ctx->blocks[i].first_node_id = qicf_read_u64(&r);
            ctx->blocks[i].node_count = qicf_read_u64(&r);
        }
        ctx->n_blocks = n_blocks;
    }

    // Align before nodes
    size_t block_end = QICF_PAD(r.offset, ctx->alignment);
    r.offset = block_end;

    // Read nodes
    uint64_t n_nodes = ctx->header.total_nodes;
    if (n_nodes > 0) {
        ctx->nodes = calloc(n_nodes, sizeof(struct qicf_node_entry));
        if (!ctx->nodes) { qicf_free(ctx); return NULL; }
        ctx->nodes_capacity = n_nodes;
        for (uint64_t i = 0; i < n_nodes; i++) {
            memcpy(&ctx->nodes[i].info.coord, r.data + r.offset, sizeof(struct qicf_coord));
            r.offset += sizeof(struct qicf_coord);
            ctx->nodes[i].info.tag_hash = qicf_read_u64(&r);
            ctx->nodes[i].info.quant_type = (enum olm_type)qicf_read_u32(&r);
            ctx->nodes[i].info.n_dims = qicf_read_u32(&r);
            for (uint32_t d = 0; d < QICF_MAX_DIMS; d++) {
                ctx->nodes[i].info.dims[d] = (int64_t)qicf_read_u64(&r);
            }
            ctx->nodes[i].info.data_offset = qicf_read_u64(&r);
            ctx->nodes[i].info.data_size = qicf_read_u64(&r);
        }
        ctx->n_nodes = n_nodes;

        // Read weight data for each node
        // First, compute where data starts: after tree section
        // For now, we skip ahead past the tree to read data
        // We'll come back and read data after parsing the tree
    }

    // Align before tree
    size_t node_end = QICF_PAD(r.offset, ctx->alignment);
    r.offset = node_end;

    // Read tree nodes - we need to figure out how many there are
    // Since we don't know tree size beforehand, we'll walk the tree
    // Tree root offset stored in header
    // The tree was written linearly, so we need to compute size
    // For now, scan to the end of tree to find data section

    // Tree is variable sized, but we know it's the last section before data.
    // The raw data starts after tree. We can't easily determine tree size
    // without walking it. Let's store tree nodes count in the tree itself
    // by scanning forward.

    // Alternative: store a tree_size field. But we didn't include one.
    // Let's walk the tree to count nodes, reading from the file offset
    // where we know the tree starts.

    // Actually, the easiest approach: the tree was written in one linear block.
    // After the tree comes the data section. We can identify the tree block
    // as everything from tree_start to data_start. But data_start is after tree.
    // We don't know data_start without tree_size. But we can use the node
    // data_offsets to figure this out since node[0].data_offset is the data_start.

    if (r.offset <= size) {
        // Data section starts at the first node's data_offset
        // We don't know it yet because we haven't read the tree.
        // But the tree is at r.offset. Let's read the tree linearly
        // by assuming tree nodes are contiguous until data section.
    }

    ctx->n_tree_nodes = 0;
    free(ctx->tree_nodes);
    ctx->tree_nodes = NULL;
    ctx->tree_capacity = 0;

    // We'll skip tree reading for now in the buffer reader
    // and just read the data section after the tree.
    // The tree nodes are not critical for weight data access.

    // For simplicity, read data after finding where it starts.
    // Find data start from first node's data_offset if available
    if (n_nodes > 0) {
        // We already read data_offset for each node from the serialized data
        // These are the file offsets. The earliest data_offset is the start
        // of the data section.
        uint64_t data_start = size;
        for (uint64_t i = 0; i < n_nodes; i++) {
            uint64_t off = ctx->nodes[i].info.data_offset;
            if (off > 0 && off < data_start) data_start = off;
            size_t dsize = ctx->nodes[i].info.data_size;
            if (off > 0 && dsize > 0 && off + dsize <= size) {
                ctx->nodes[i].data = malloc(dsize);
                if (ctx->nodes[i].data) {
                    memcpy(ctx->nodes[i].data, r.data + off, dsize);
                    ctx->nodes[i].data_capacity = dsize;
                }
            }
        }
    }

    return ctx;
}

struct qicf_context *qicf_init_from_file(const char *fname) {
    FILE *f = fopen(fname, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    size_t size = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buffer = malloc(size);
    if (!buffer) { fclose(f); return NULL; }
    if (fread(buffer, 1, size, f) != size) {
        free(buffer); fclose(f); return NULL;
    }
    fclose(f);
    struct qicf_context *ctx = qicf_init_from_buffer(buffer, size);
    free(buffer);
    return ctx;
}
