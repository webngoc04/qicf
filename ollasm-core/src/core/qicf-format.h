#ifndef QICF_FORMAT_H
#define QICF_FORMAT_H

#include "ollasm-types.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

#define QICF_MAGIC       "QICF"
#define QICF_MAGIC_LE    0x46434951
#define QICF_VERSION     1

#define QICF_MODEL_NAME_LEN 256
#define QICF_AUTHOR_LEN     128
#define QICF_BLOCK_NAME_LEN 64
#define QICF_DESC_LEN       256
#define QICF_MAX_DIMS       4
#define QICF_MAX_ALGO_FLAGS 64

#define QICF_INDEX_TREE_ORDER 16

#define QICF_ALGO_BIT_ROUTE_SEMANTIC   (1ULL << 0)
#define QICF_ALGO_BIT_ROUTE_SPATIAL    (1ULL << 1)
#define QICF_ALGO_BIT_ROUTE_HYBRID     (1ULL << 2)
#define QICF_ALGO_BIT_ADAPTIVE_QUANT   (1ULL << 3)
#define QICF_ALGO_BIT_COW_TRAINING     (1ULL << 4)

#define QICF_DOMAIN_LINGUISTIC  0u
#define QICF_DOMAIN_COGNITIVE   1u
#define QICF_DOMAIN_EMOTIONAL   2u
#define QICF_DOMAIN_SHIFT       62u
#define QICF_DOMAIN_MASK        (3ULL << QICF_DOMAIN_SHIFT)

static inline uint32_t qicf_domain_from_tag(uint64_t tag_hash) {
    return (uint32_t)((tag_hash >> QICF_DOMAIN_SHIFT) & 3u);
}

static inline uint64_t qicf_tag_with_domain(uint64_t base_hash, uint32_t domain) {
    return (base_hash & ~QICF_DOMAIN_MASK) | ((uint64_t)(domain & 3u) << QICF_DOMAIN_SHIFT);
}

struct qicf_header {
    char     magic[4];
    uint32_t version;
    char     model_name[QICF_MODEL_NAME_LEN];
    char     author[QICF_AUTHOR_LEN];
    uint64_t created_at;
    uint64_t total_blocks;
    uint64_t total_nodes;
    uint32_t context_len;
    uint32_t embed_dim;
    uint64_t algo_flags;
    uint64_t index_tree_root;
};

struct qicf_coord {
    int32_t x, y, z;
};

struct qicf_block_info {
    char     name[QICF_BLOCK_NAME_LEN];
    char     description[QICF_DESC_LEN];
    struct   qicf_coord min_coord;
    struct   qicf_coord max_coord;
    uint64_t tag_hash;
};

struct qicf_node_info {
    struct qicf_coord coord;
    uint64_t tag_hash;
    enum olm_type quant_type;
    int64_t  dims[QICF_MAX_DIMS];
    uint32_t n_dims;
    uint32_t checksum;
    uint64_t data_offset;
    uint64_t data_size;
};

#define QICF_NODE_CHECKSUM_SEED 0xBADC0FFE

uint32_t qicf_node_checksum(const void *data, size_t data_size);

struct qicf_block_entry {
    struct qicf_block_info info;
    uint64_t first_node_id;
    uint64_t node_count;
};

struct qicf_index_tree_node {
    uint64_t is_leaf;
    uint64_t key_count;
    uint64_t keys[QICF_INDEX_TREE_ORDER - 1];
    uint64_t values[QICF_INDEX_TREE_ORDER - 1];
    uint64_t children[QICF_INDEX_TREE_ORDER];
};

struct qicf_node_entry {
    struct qicf_node_info info;
    uint64_t file_data_offset;
    void *data;
    size_t data_capacity;
};

struct qicf_context {
    struct qicf_header header;
    struct qicf_node_entry *nodes;
    uint64_t n_nodes;
    uint64_t nodes_capacity;
    struct qicf_block_entry *blocks;
    uint64_t n_blocks;
    uint64_t blocks_capacity;
    struct qicf_index_tree_node *tree_nodes;
    uint64_t n_tree_nodes;
    uint64_t tree_capacity;
    size_t alignment;
    void *backend_data;
};

struct qicf_context *qicf_init_empty(void);
struct qicf_context *qicf_init_from_file(const char *fname);
struct qicf_context *qicf_init_from_buffer(const void *data, size_t size);
void qicf_free(struct qicf_context *ctx);

uint32_t     qicf_get_version(const struct qicf_context *ctx);
const char * qicf_get_model_name(const struct qicf_context *ctx);
const char * qicf_get_author(const struct qicf_context *ctx);
uint64_t     qicf_get_created_at(const struct qicf_context *ctx);
uint64_t     qicf_get_total_blocks(const struct qicf_context *ctx);
uint64_t     qicf_get_total_nodes(const struct qicf_context *ctx);
uint32_t     qicf_get_context_len(const struct qicf_context *ctx);
uint32_t     qicf_get_embed_dim(const struct qicf_context *ctx);
uint64_t     qicf_get_algo_flags(const struct qicf_context *ctx);

void qicf_set_version(struct qicf_context *ctx, uint32_t version);
void qicf_set_model_name(struct qicf_context *ctx, const char *name);
void qicf_set_author(struct qicf_context *ctx, const char *author);
void qicf_set_created_at(struct qicf_context *ctx, uint64_t ts);
void qicf_set_context_len(struct qicf_context *ctx, uint32_t len);
void qicf_set_embed_dim(struct qicf_context *ctx, uint32_t dim);
void qicf_set_algo_flags(struct qicf_context *ctx, uint64_t flags);
void qicf_set_algo_flag(struct qicf_context *ctx, uint64_t flag_bit);
void qicf_clear_algo_flag(struct qicf_context *ctx, uint64_t flag_bit);

uint64_t qicf_add_block(struct qicf_context *ctx, const struct qicf_block_info *block);
int64_t  qicf_find_block_by_name(const struct qicf_context *ctx, const char *name);
int64_t  qicf_find_block_by_tag(const struct qicf_context *ctx, uint64_t tag_hash);
uint64_t qicf_get_block_count(const struct qicf_context *ctx);
struct qicf_block_info qicf_get_block(const struct qicf_context *ctx, uint64_t block_id);

uint64_t qicf_add_node(struct qicf_context *ctx, uint64_t block_id,
                       const struct qicf_node_info *node,
                       const void *data, size_t data_size);
int64_t  qicf_find_node_by_tag(const struct qicf_context *ctx, uint64_t tag_hash);
int64_t  qicf_find_node_by_coord(const struct qicf_context *ctx,
                                 int32_t x, int32_t y, int32_t z);
uint64_t qicf_get_node_count(const struct qicf_context *ctx);
struct qicf_node_info qicf_get_node(const struct qicf_context *ctx, uint64_t node_id);
void *   qicf_get_node_data(struct qicf_context *ctx, uint64_t node_id);
const void * qicf_get_node_data_const(const struct qicf_context *ctx, uint64_t node_id);

uint64_t qicf_get_index_tree_root(const struct qicf_context *ctx);

bool qicf_write_to_file_ptr(const struct qicf_context *ctx, FILE *file);
bool qicf_write_to_file(const struct qicf_context *ctx, const char *fname);

#endif
