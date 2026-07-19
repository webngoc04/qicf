#ifndef OLLASM_FORMAT_H
#define OLLASM_FORMAT_H

#include "ollasm-types.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

#define OLM_MAGIC     "OLLM"
#define OLM_MAGIC_V2  "OLM2"
#define OLM_VERSION   1

#define OLM_KEY_ALIGNMENT     "general.alignment"
#define OLM_KEY_ARCH          "general.architecture"
#define OLM_KEY_DESC          "general.description"
#define OLM_KEY_NAME          "general.name"
#define OLM_KEY_N_EMBD        "llama.embedding_length"
#define OLM_KEY_N_HEAD        "llama.head_count"
#define OLM_KEY_N_LAYER       "llama.block_count"
#define OLM_KEY_CONTEXT_LEN   "llama.context_length"

#define OLM_DEFAULT_ALIGNMENT 64

enum olm_kv_type {
    OLM_KV_UINT8   = 0,
    OLM_KV_INT8    = 1,
    OLM_KV_UINT16  = 2,
    OLM_KV_INT16   = 3,
    OLM_KV_UINT32  = 4,
    OLM_KV_INT32   = 5,
    OLM_KV_FLOAT32 = 6,
    OLM_KV_BOOL    = 7,
    OLM_KV_STRING  = 8,
    OLM_KV_ARRAY   = 9,
    OLM_KV_UINT64  = 10,
    OLM_KV_INT64   = 11,
    OLM_KV_FLOAT64 = 12,
    OLM_KV_BFLOAT16 = 13,
    OLM_KV_COUNT
};

struct olm_context;

struct olm_init_params {
    bool no_alloc;
    struct olm_context **ctx;
};

typedef size_t (*olm_reader_callback_t)(void *userdata, void *output, uint64_t offset, size_t len);

struct olm_context *olm_init_empty(void);
struct olm_context *olm_init_from_file(const char *fname, struct olm_init_params params);
struct olm_context *olm_init_from_buffer(const void *data, size_t size, struct olm_init_params params);
struct olm_context *olm_init_from_callback(olm_reader_callback_t cb, void *userdata, size_t max_read, uint64_t max_size, struct olm_init_params params);
void olm_free(struct olm_context *ctx);

const char *olm_kv_type_name(enum olm_kv_type type);

uint32_t olm_get_version(const struct olm_context *ctx);
size_t   olm_get_alignment(const struct olm_context *ctx);
size_t   olm_get_data_offset(const struct olm_context *ctx);

int64_t      olm_get_n_kv(const struct olm_context *ctx);
int64_t      olm_find_key(const struct olm_context *ctx, const char *key);
const char * olm_get_key(const struct olm_context *ctx, int64_t key_id);
enum olm_kv_type olm_get_kv_type(const struct olm_context *ctx, int64_t key_id);
enum olm_kv_type olm_get_arr_type(const struct olm_context *ctx, int64_t key_id);

uint8_t      olm_get_val_u8(const struct olm_context *ctx, int64_t key_id);
int8_t       olm_get_val_i8(const struct olm_context *ctx, int64_t key_id);
uint16_t     olm_get_val_u16(const struct olm_context *ctx, int64_t key_id);
int16_t      olm_get_val_i16(const struct olm_context *ctx, int64_t key_id);
uint32_t     olm_get_val_u32(const struct olm_context *ctx, int64_t key_id);
int32_t      olm_get_val_i32(const struct olm_context *ctx, int64_t key_id);
float        olm_get_val_f32(const struct olm_context *ctx, int64_t key_id);
uint64_t     olm_get_val_u64(const struct olm_context *ctx, int64_t key_id);
int64_t      olm_get_val_i64(const struct olm_context *ctx, int64_t key_id);
double       olm_get_val_f64(const struct olm_context *ctx, int64_t key_id);
bool         olm_get_val_bool(const struct olm_context *ctx, int64_t key_id);
const char * olm_get_val_str(const struct olm_context *ctx, int64_t key_id);
const void * olm_get_val_data(const struct olm_context *ctx, int64_t key_id);
size_t       olm_get_arr_n(const struct olm_context *ctx, int64_t key_id);
const void * olm_get_arr_data(const struct olm_context *ctx, int64_t key_id);
const char * olm_get_arr_str(const struct olm_context *ctx, int64_t key_id, size_t i);

int64_t      olm_get_n_tensors(const struct olm_context *ctx);
int64_t      olm_find_tensor(const struct olm_context *ctx, const char *name);
size_t       olm_get_tensor_offset(const struct olm_context *ctx, int64_t tensor_id);
const char * olm_get_tensor_name(const struct olm_context *ctx, int64_t tensor_id);
const int64_t * olm_get_tensor_ne(const struct olm_context *ctx, int64_t tensor_id);
enum olm_type olm_get_tensor_type(const struct olm_context *ctx, int64_t tensor_id);

int64_t olm_remove_key(struct olm_context *ctx, const char *key);

void olm_set_val_u8(struct olm_context *ctx, const char *key, uint8_t val);
void olm_set_val_i8(struct olm_context *ctx, const char *key, int8_t val);
void olm_set_val_u16(struct olm_context *ctx, const char *key, uint16_t val);
void olm_set_val_i16(struct olm_context *ctx, const char *key, int16_t val);
void olm_set_val_u32(struct olm_context *ctx, const char *key, uint32_t val);
void olm_set_val_i32(struct olm_context *ctx, const char *key, int32_t val);
void olm_set_val_f32(struct olm_context *ctx, const char *key, float val);
void olm_set_val_u64(struct olm_context *ctx, const char *key, uint64_t val);
void olm_set_val_i64(struct olm_context *ctx, const char *key, int64_t val);
void olm_set_val_f64(struct olm_context *ctx, const char *key, double val);
void olm_set_val_bool(struct olm_context *ctx, const char *key, bool val);
void olm_set_val_str(struct olm_context *ctx, const char *key, const char *val);
void olm_set_arr_data(struct olm_context *ctx, const char *key, enum olm_kv_type type, const void *data, size_t n);
void olm_set_arr_str(struct olm_context *ctx, const char *key, const char **data, size_t n);
void olm_set_kv(struct olm_context *ctx, const struct olm_context *src);

struct olm_tensor_info_entry {
    const char *name;
    enum olm_type type;
    int64_t ne[OLM_MAX_DIMS];
    size_t offset;
};

void olm_add_tensor(struct olm_context *ctx, const struct olm_tensor_info_entry *tensor);
void olm_set_tensor_type(struct olm_context *ctx, const char *name, enum olm_type type);
void olm_set_tensor_data(struct olm_context *ctx, const char *name, const void *data);

bool olm_write_to_file_ptr(const struct olm_context *ctx, FILE *file, bool only_meta);
bool olm_write_to_file(const struct olm_context *ctx, const char *fname, bool only_meta);

size_t olm_get_meta_size(const struct olm_context *ctx);
void   olm_get_meta_data(const struct olm_context *ctx, void *data);

size_t olm_type_size(enum olm_type type);
size_t olm_block_size(enum olm_type type);
int64_t olm_type_nelements(enum olm_type type);
const char *olm_type_name(enum olm_type type);

// Low-level accessors for model loading
size_t olm_get_data_offset(const struct olm_context *ctx);
const void *olm_get_tensor_data(const struct olm_context *ctx, int64_t tensor_id);

#endif
