#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE

#include "qicf-converter.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

static uint32_t xxh32_hash(const uint8_t *data, size_t len, uint32_t seed) {
    uint32_t h = seed;
    for (size_t i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x85EBCA6B;
        h ^= h >> 16;
    }
    return h;
}

static int32_t map_dimension(int64_t idx, int64_t total, int grid_scale, int offset) {
    if (total <= 1) return offset;
    double ratio = (double)idx / (double)(total - 1);
    return (int32_t)(ratio * grid_scale) + offset;
}

struct qicf_conv_context *qicf_conv_init(int grid_scale) {
    struct qicf_conv_context *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;

    ctx->output_ctx = qicf_init_empty();
    if (!ctx->output_ctx) {
        free(ctx);
        return NULL;
    }

    ctx->grid_scale = (grid_scale > 0) ? grid_scale : QICF_CONV_GRID_SCALE;
    ctx->current_block_id = 0;
    ctx->current_node_id = 0;

    memset(&ctx->projection, 0, sizeof(ctx->projection));

    return ctx;
}

void qicf_conv_free(struct qicf_conv_context *ctx) {
    if (!ctx) return;
    if (ctx->projection.mappings) free(ctx->projection.mappings);
    if (ctx->output_ctx) qicf_free(ctx->output_ctx);
    free(ctx);
}

struct qicf_conv_projection qicf_conv_project_2d_to_3d(
    struct qicf_conv_context *ctx,
    const struct qicf_conv_2d_tensor *tensor,
    uint64_t num_rows,
    uint64_t num_cols,
    enum qicf_conv_proj_method method) {

    struct qicf_conv_projection proj;
    memset(&proj, 0, sizeof(proj));
    proj.method = method;

    if (num_rows == 0 || num_cols == 0) return proj;

    uint64_t cluster_size = 64;
    uint64_t num_clusters_row = (num_rows + cluster_size - 1) / cluster_size;
    uint64_t num_clusters_col = (num_cols + cluster_size - 1) / cluster_size;
    proj.num_mappings = num_clusters_row * num_clusters_col;

    proj.mappings = calloc(proj.num_mappings, sizeof(struct qicf_conv_3d_mapping));
    if (!proj.mappings) { proj.num_mappings = 0; return proj; }

    float tensor_density_factor = 0.5f;
    if (tensor && tensor->data && tensor->type == OLM_TYPE_F32 &&
        tensor->data_size >= num_rows * num_cols * sizeof(float)) {
        float sum_abs = 0.0f;
        const float *w = (const float *)tensor->data;
        uint64_t total = num_rows * num_cols;
        for (uint64_t i = 0; i < total; i++) {
            sum_abs += fabsf(w[i]);
        }
        tensor_density_factor = (sum_abs / total);
        if (tensor_density_factor > 1.0f) tensor_density_factor = 1.0f;
    }

    uint64_t idx = 0;
    for (uint64_t r = 0; r < num_clusters_row; r++) {
        for (uint64_t c = 0; c < num_clusters_col; c++) {
            struct qicf_conv_3d_mapping *m = &proj.mappings[idx++];
            uint64_t row_start = r * cluster_size;
            uint64_t row_end = (r + 1) * cluster_size;
            if (row_end > num_rows) row_end = num_rows;
            uint64_t col_start = c * cluster_size;
            uint64_t col_end = (c + 1) * cluster_size;
            if (col_end > num_cols) col_end = num_cols;

            m->original_row_start = row_start;
            m->original_row_end = row_end;
            m->original_col_start = col_start;
            m->original_col_end = col_end;

            m->x = map_dimension(r, num_clusters_row, ctx->grid_scale, 0);
            m->y = map_dimension(c, num_clusters_col, ctx->grid_scale, 0);

            switch (method) {
                case QICF_CONV_PROJ_SEMANTIC_HASH: {
                    uint64_t hash_input = (uint64_t)row_start ^ (uint64_t)col_start;
                    m->z = (int32_t)(xxh32_hash((uint8_t*)&hash_input, sizeof(hash_input), 42) % ctx->grid_scale);
                    break;
                }
                case QICF_CONV_PROJ_DENSITY_ADAPTIVE: {
                    uint64_t range = row_end - row_start;
                    m->z = (int32_t)((range * 100) % ctx->grid_scale);
                    break;
                }
                case QICF_CONV_PROJ_LINEAR:
                default:
                    m->z = map_dimension(r + c, num_clusters_row + num_clusters_col, ctx->grid_scale, 0);
                    break;
            }

            m->extent_x = map_dimension(1, num_clusters_row, ctx->grid_scale, 0);
            m->extent_y = map_dimension(1, num_clusters_col, ctx->grid_scale, 0);
            m->extent_z = 1;

            if (tensor && tensor->data) {
                uint64_t block_elems = (row_end - row_start) * (col_end - col_start);
                const float *w = (const float *)tensor->data + row_start * num_cols + col_start;
                qicf_conv_compute_density(m, w, block_elems);
                m->assigned_bit_width = qicf_conv_select_bit_width(m->density);
            } else {
                m->density = tensor_density_factor;
                m->assigned_bit_width = qicf_conv_select_bit_width(m->density);
            }
        }
    }

    if (proj.num_mappings > 0) {
        proj.grid_min.x = proj.mappings[0].x;
        proj.grid_min.y = proj.mappings[0].y;
        proj.grid_min.z = proj.mappings[0].z;
        proj.grid_max = proj.grid_min;

        for (uint64_t i = 1; i < proj.num_mappings; i++) {
            if (proj.mappings[i].x < proj.grid_min.x) proj.grid_min.x = proj.mappings[i].x;
            if (proj.mappings[i].y < proj.grid_min.y) proj.grid_min.y = proj.mappings[i].y;
            if (proj.mappings[i].z < proj.grid_min.z) proj.grid_min.z = proj.mappings[i].z;
            if (proj.mappings[i].x > proj.grid_max.x) proj.grid_max.x = proj.mappings[i].x;
            if (proj.mappings[i].y > proj.grid_max.y) proj.grid_max.y = proj.mappings[i].y;
            if (proj.mappings[i].z > proj.grid_max.z) proj.grid_max.z = proj.mappings[i].z;
        }
    }

    if (ctx->projection.mappings) free(ctx->projection.mappings);
    ctx->projection = proj;

    return proj;
}

struct qicf_block_info qicf_conv_create_block(
    struct qicf_conv_context *ctx,
    const char *name,
    const char *description,
    const struct qicf_conv_3d_mapping *mapping) {

    struct qicf_block_info binfo;
    memset(&binfo, 0, sizeof(binfo));
    strncpy(binfo.name, name, QICF_BLOCK_NAME_LEN - 1);
    strncpy(binfo.description, description, QICF_DESC_LEN - 1);

    binfo.min_coord.x = mapping->x;
    binfo.min_coord.y = mapping->y;
    binfo.min_coord.z = mapping->z;
    binfo.max_coord.x = mapping->x + mapping->extent_x;
    binfo.max_coord.y = mapping->y + mapping->extent_y;
    binfo.max_coord.z = mapping->z + mapping->extent_z;

    uint64_t hash_input = (uint64_t)mapping->x ^
                         ((uint64_t)mapping->y << 16) ^
                         ((uint64_t)mapping->z << 32);
    binfo.tag_hash = xxh32_hash((uint8_t*)&hash_input, sizeof(hash_input), 0xDEAD);

    qicf_add_block(ctx->output_ctx, &binfo);

    return binfo;
}

uint64_t qicf_conv_create_node(
    struct qicf_conv_context *ctx,
    uint64_t block_id,
    const struct qicf_conv_3d_mapping *mapping,
    const void *weight_data,
    size_t weight_size,
    enum olm_type quant_type) {

    struct qicf_node_info ninfo;
    memset(&ninfo, 0, sizeof(ninfo));
    ninfo.coord.x = mapping->x;
    ninfo.coord.y = mapping->y;
    ninfo.coord.z = mapping->z;
    ninfo.quant_type = quant_type;
    ninfo.n_dims = 2;
    ninfo.dims[0] = mapping->original_row_end - mapping->original_row_start;
    ninfo.dims[1] = mapping->original_col_end - mapping->original_col_start;
    ninfo.data_offset = 0;
    ninfo.data_size = weight_size;

    uint64_t tag_input = (uint64_t)mapping->x ^
                        ((uint64_t)mapping->y << 10) ^
                        ((uint64_t)mapping->z << 20) ^
                        (block_id << 30);
    ninfo.tag_hash = xxh32_hash((uint8_t*)&tag_input, sizeof(tag_input), block_id);

    qicf_add_node(ctx->output_ctx, block_id, &ninfo, weight_data, weight_size);

    return ctx->current_node_id++;
}

bool qicf_conv_write_qicf(
    struct qicf_conv_context *ctx,
    const char *output_path) {
    return qicf_write_to_file(ctx->output_ctx, output_path);
}

void qicf_conv_compute_density(
    struct qicf_conv_3d_mapping *mapping,
    const float *weights,
    uint64_t num_weights) {

    if (num_weights == 0) { mapping->density = 0.0f; return; }

    double sum_abs = 0.0;
    double sum_sq = 0.0;
    for (uint64_t i = 0; i < num_weights; i++) {
        float w = weights[i];
        sum_abs += fabsf(w);
        sum_sq += (double)w * (double)w;
    }

    float mean_abs = (float)(sum_abs / num_weights);
    float variance = (float)(sum_sq / num_weights) - mean_abs * mean_abs;
    if (variance < 0) variance = 0;
    float std_dev = sqrtf(variance);

    if (std_dev > 0.5f && mean_abs > 0.1f) {
        mapping->density = 1.0f;
    } else if (std_dev > 0.1f && mean_abs > 0.01f) {
        mapping->density = 0.6f;
    } else {
        mapping->density = 0.2f;
    }
}

uint8_t qicf_conv_select_bit_width(float density) {
    if (density >= 0.8f) return 16;
    if (density >= 0.5f) return 8;
    if (density >= 0.3f) return 4;
    if (density >= 0.1f) return 2;
    return 1;
}
