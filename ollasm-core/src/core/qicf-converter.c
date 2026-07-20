#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE

#include "qicf-converter.h"
#include "ollasm-format.h"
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

            if (tensor && tensor->data && tensor->type == OLM_TYPE_F32 &&
                tensor->data_size >= num_rows * num_cols * sizeof(float)) {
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

struct qicf_conv_projection qicf_conv_project_kmeans(
    struct qicf_conv_context *ctx,
    const float *weight_data,
    uint64_t num_rows,
    uint64_t num_cols,
    uint32_t k_clusters,
    uint32_t max_iterations) {

    struct qicf_conv_projection proj;
    memset(&proj, 0, sizeof(proj));
    proj.method = QICF_CONV_PROJ_LINEAR;

    if (num_rows == 0 || num_cols == 0 || k_clusters == 0) return proj;
    if (k_clusters > 256) k_clusters = 256;
    if (max_iterations == 0) max_iterations = 50;

    uint64_t n_points = num_rows;
    float (*points)[2] = malloc(n_points * sizeof(float[2]));
    if (!points) return proj;

    for (uint64_t i = 0; i < n_points; i++) {
        float row_sum = 0.0f;
        for (uint64_t j = 0; j < num_cols; j++) {
            row_sum += weight_data ? fabsf(weight_data[i * num_cols + j]) : 1.0f;
        }
        points[i][0] = (float)i;
        points[i][1] = row_sum / (float)num_cols;
    }

    float (*centroids)[2] = calloc(k_clusters, sizeof(float[2]));
    uint32_t *assignments = calloc(n_points, sizeof(uint32_t));
    uint32_t *counts = calloc(k_clusters, sizeof(uint32_t));
    if (!centroids || !assignments || !counts) {
        free(points); free(centroids); free(assignments); free(counts);
        return proj;
    }

    for (uint32_t k = 0; k < k_clusters; k++) {
        uint64_t idx = (k * n_points) / k_clusters;
        if (idx >= n_points) idx = n_points - 1;
        centroids[k][0] = points[idx][0];
        centroids[k][1] = points[idx][1];
    }

    for (uint32_t iter = 0; iter < max_iterations; iter++) {
        uint32_t changed = 0;
        for (uint64_t i = 0; i < n_points; i++) {
            float best_dist = INFINITY;
            uint32_t best_k = 0;
            for (uint32_t k = 0; k < k_clusters; k++) {
                float dx = points[i][0] - centroids[k][0];
                float dy = points[i][1] - centroids[k][1];
                float dist = dx * dx + dy * dy;
                if (dist < best_dist) {
                    best_dist = dist;
                    best_k = k;
                }
            }
            if (assignments[i] != best_k) {
                assignments[i] = best_k;
                changed++;
            }
        }
        if (changed == 0) break;

        memset(centroids, 0, k_clusters * sizeof(float[2]));
        memset(counts, 0, k_clusters * sizeof(uint32_t));
        for (uint64_t i = 0; i < n_points; i++) {
            uint32_t k = assignments[i];
            centroids[k][0] += points[i][0];
            centroids[k][1] += points[i][1];
            counts[k]++;
        }
        for (uint32_t k = 0; k < k_clusters; k++) {
            if (counts[k] > 0) {
                centroids[k][0] /= (float)counts[k];
                centroids[k][1] /= (float)counts[k];
            }
        }
    }

    uint64_t *cluster_sizes = calloc(k_clusters, sizeof(uint64_t));
    uint64_t *cluster_starts = calloc(k_clusters, sizeof(uint64_t));
    if (!cluster_sizes || !cluster_starts) {
        free(points); free(centroids); free(assignments); free(counts);
        free(cluster_sizes); free(cluster_starts);
        return proj;
    }

    for (uint64_t i = 0; i < n_points; i++) {
        cluster_sizes[assignments[i]]++;
    }

    uint64_t total_mappings = 0;
    for (uint32_t k = 0; k < k_clusters; k++) {
        if (cluster_sizes[k] > 0) total_mappings++;
    }

    if (total_mappings == 0) {
        free(points); free(centroids); free(assignments); free(counts);
        free(cluster_sizes); free(cluster_starts);
        return proj;
    }

    proj.mappings = calloc(total_mappings, sizeof(struct qicf_conv_3d_mapping));
    if (!proj.mappings) {
        free(points); free(centroids); free(assignments); free(counts);
        free(cluster_sizes); free(cluster_starts);
        return proj;
    }

    uint64_t cluster_idx = 0;
    for (uint32_t k = 0; k < k_clusters; k++) {
        if (cluster_sizes[k] == 0) continue;

        struct qicf_conv_3d_mapping *m = &proj.mappings[cluster_idx];
        uint64_t start_row = n_points, end_row = 0;
        for (uint64_t i = 0; i < n_points; i++) {
            if (assignments[i] == k) {
                if (i < start_row) start_row = i;
                if (i > end_row) end_row = i;
            }
        }

        m->original_row_start = start_row;
        m->original_row_end = end_row + 1;
        m->original_col_start = 0;
        m->original_col_end = num_cols;

        m->x = (int32_t)((float)centroids[k][0] * ctx->grid_scale / (float)num_rows);
        m->y = (int32_t)(centroids[k][1] * 100.0f);
        m->z = (int32_t)((float)k * ctx->grid_scale / (float)k_clusters);

        m->extent_x = ctx->grid_scale / (int32_t)k_clusters;
        if (m->extent_x < 1) m->extent_x = 1;
        m->extent_y = 10;
        m->extent_z = 1;

        if (weight_data) {
            uint64_t block_elems = (end_row + 1 - start_row) * num_cols;
            qicf_conv_compute_density(m, weight_data + start_row * num_cols, block_elems);
        } else {
            m->density = 0.5f;
        }
        m->assigned_bit_width = qicf_conv_select_bit_width(m->density);

        cluster_idx++;
    }

    proj.num_mappings = cluster_idx;
    if (cluster_idx > 0) {
        proj.grid_min = (struct qicf_coord){
            proj.mappings[0].x, proj.mappings[0].y, proj.mappings[0].z
        };
        proj.grid_max = proj.grid_min;
        for (uint64_t i = 1; i < cluster_idx; i++) {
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

    free(points);
    free(centroids);
    free(assignments);
    free(counts);
    free(cluster_sizes);
    free(cluster_starts);

    return proj;
}

bool qicf_conv_from_gguf(struct qicf_conv_context *ctx, const char *gguf_path) {
    struct olm_init_params params = { .no_alloc = false, .ctx = NULL };
    struct olm_context *olm = olm_init_from_file(gguf_path, params);
    if (!olm) {
        fprintf(stderr, "Failed to load GGUF model: %s\n", gguf_path);
        return false;
    }

    qicf_set_model_name(ctx->output_ctx, "Projected GGUF Model");
    qicf_set_author(ctx->output_ctx, "ollasm-core");

    int64_t n_tensors = olm_get_n_tensors(olm);
    for (int64_t i = 0; i < n_tensors; i++) {
        const char *name = olm_get_tensor_name(olm, i);
        enum olm_type type = olm_get_tensor_type(olm, i);
        const int64_t *ne = olm_get_tensor_ne(olm, i);
        const void *data = olm_get_tensor_data(olm, i);
        if (!data) continue;

        uint64_t block_sz = olm_type_nelements(type);
        if (block_sz <= 0) block_sz = 1;
        uint64_t type_sz = olm_type_size(type);

        uint64_t rows = ne[0];
        uint64_t cols = (ne[1] > 0) ? ne[1] : 1;
        uint64_t total_elements = rows * cols;
        uint64_t total_blocks = (total_elements + block_sz - 1) / block_sz;
        size_t total_bytes = total_blocks * type_sz;

        struct qicf_conv_2d_tensor t2d = {
            .name = name,
            .type = type,
            .n_dims = 2,
            .data = data,
            .data_size = total_bytes
        };
        t2d.dims[0] = rows;
        t2d.dims[1] = cols;

        struct qicf_conv_projection proj = qicf_conv_project_2d_to_3d(ctx, &t2d, rows, cols, QICF_CONV_PROJ_SEMANTIC_HASH);

        char desc[256];
        snprintf(desc, sizeof(desc), "Projected tensor %s (%lu x %lu)", name, (unsigned long)rows, (unsigned long)cols);
        
        for (uint64_t m_idx = 0; m_idx < proj.num_mappings; m_idx++) {
            struct qicf_conv_3d_mapping *m = &proj.mappings[m_idx];
            qicf_conv_create_block(ctx, name, desc, m);
            
            uint64_t block_id = ctx->current_block_id++;

            uint64_t block_rows = m->original_row_end - m->original_row_start;
            uint64_t block_cols = m->original_col_end - m->original_col_start;
            uint64_t node_elements = block_rows * block_cols;
            uint64_t node_blocks = (node_elements + block_sz - 1) / block_sz;
            size_t weight_size = node_blocks * type_sz;

            uint64_t start_element_idx = m->original_row_start * cols + m->original_col_start;
            uint64_t start_block_idx = start_element_idx / block_sz;
            size_t offset = start_block_idx * type_sz;
            if (offset >= total_bytes) continue;

            const uint8_t *weight_ptr = (const uint8_t *)data + offset;
            size_t max_allowed_size = total_bytes - offset;
            if (weight_size > max_allowed_size) {
                weight_size = max_allowed_size;
            }

            qicf_conv_create_node(ctx, (uint64_t)block_id, m, weight_ptr, weight_size, type);
        }
    }

    olm_free(olm);
    return true;
}
