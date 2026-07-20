#ifndef QICF_CONVERTER_H
#define QICF_CONVERTER_H

#include "qicf-format.h"
#include "ollasm-types.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define QICF_CONV_MAX_DIMS      4
#define QICF_CONV_GRID_SCALE    1000

enum qicf_conv_proj_method {
    QICF_CONV_PROJ_LINEAR,
    QICF_CONV_PROJ_SEMANTIC_HASH,
    QICF_CONV_PROJ_DENSITY_ADAPTIVE,
};

struct qicf_conv_2d_tensor {
    const char *name;
    enum olm_type type;
    int64_t dims[QICF_CONV_MAX_DIMS];
    uint32_t n_dims;
    const void *data;
    size_t data_size;
};

struct qicf_conv_3d_mapping {
    int32_t x, y, z;
    int32_t extent_x, extent_y, extent_z;
    uint64_t original_row_start;
    uint64_t original_row_end;
    uint64_t original_col_start;
    uint64_t original_col_end;
    float density;
    uint8_t assigned_bit_width;
};

struct qicf_conv_projection {
    struct qicf_conv_3d_mapping *mappings;
    uint64_t num_mappings;
    struct qicf_coord grid_min;
    struct qicf_coord grid_max;
    enum qicf_conv_proj_method method;
};

struct qicf_conv_context {
    struct qicf_context *output_ctx;
    struct qicf_conv_projection projection;
    uint64_t current_block_id;
    uint64_t current_node_id;
    int      grid_scale;
};

struct qicf_conv_context *qicf_conv_init(int grid_scale);

void qicf_conv_free(struct qicf_conv_context *ctx);

struct qicf_conv_projection qicf_conv_project_2d_to_3d(
    struct qicf_conv_context *ctx,
    const struct qicf_conv_2d_tensor *tensor,
    uint64_t num_rows,
    uint64_t num_cols,
    enum qicf_conv_proj_method method);

struct qicf_block_info qicf_conv_create_block(
    struct qicf_conv_context *ctx,
    const char *name,
    const char *description,
    const struct qicf_conv_3d_mapping *mapping);

uint64_t qicf_conv_create_node(
    struct qicf_conv_context *ctx,
    uint64_t block_id,
    const struct qicf_conv_3d_mapping *mapping,
    const void *weight_data,
    size_t weight_size,
    enum olm_type quant_type);

bool qicf_conv_write_qicf(
    struct qicf_conv_context *ctx,
    const char *output_path);

void qicf_conv_compute_density(
    struct qicf_conv_3d_mapping *mapping,
    const float *weights,
    uint64_t num_weights);

uint8_t qicf_conv_select_bit_width(float density);

struct qicf_conv_projection qicf_conv_project_kmeans(
    struct qicf_conv_context *ctx,
    const float *weight_data,
    uint64_t num_rows,
    uint64_t num_cols,
    uint32_t k_clusters,
    uint32_t max_iterations);

bool qicf_conv_from_gguf(
    struct qicf_conv_context *ctx,
    const char *gguf_path);

#endif
