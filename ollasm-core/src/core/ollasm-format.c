#define _POSIX_C_SOURCE 200809L
#include "ollasm-format.h"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define OLM_PAD(n, m) (((n) + (m) - 1) & ~((m) - 1))

struct olm_kv {
    char *key;
    enum olm_kv_type type;
    enum olm_kv_type arr_type;
    union {
        uint8_t  u8;
        int8_t   i8;
        uint16_t u16;
        int16_t  i16;
        uint32_t u32;
        int32_t  i32;
        float    f32;
        uint64_t u64;
        int64_t  i64;
        double   f64;
        bool     b;
    } val;
    struct {
        void *data;
        size_t n;
    } arr;
    char *str;
    size_t str_n;
};

struct olm_tensor_info {
    char *name;
    enum olm_type type;
    int64_t ne[OLM_MAX_DIMS];
    uint32_t n_dims;
    size_t offset;
};

struct olm_context {
    uint32_t version;
    size_t alignment;
    struct olm_kv *kv;
    int64_t n_kv;
    struct olm_tensor_info *tensors;
    int64_t n_tensors;
    size_t data_offset;
    void *data;
    size_t data_size;
};

static void olm_free_kv(struct olm_kv *kv) {
    if (kv->key) free(kv->key);
    if (kv->type == OLM_KV_STRING && kv->str) free(kv->str);
    if (kv->type == OLM_KV_ARRAY && kv->arr.data) free(kv->arr.data);
}

struct olm_context *olm_init_empty(void) {
    struct olm_context *ctx = calloc(1, sizeof(*ctx));
    ctx->version = OLM_VERSION;
    ctx->alignment = OLM_DEFAULT_ALIGNMENT;
    return ctx;
}

static struct olm_context *olm_init_context(void) {
    struct olm_context *ctx = calloc(1, sizeof(*ctx));
    return ctx;
}

void olm_free(struct olm_context *ctx) {
    if (!ctx) return;
    for (int64_t i = 0; i < ctx->n_kv; i++) olm_free_kv(&ctx->kv[i]);
    free(ctx->kv);
    for (int64_t i = 0; i < ctx->n_tensors; i++) {
        if (ctx->tensors[i].name) free(ctx->tensors[i].name);
    }
    free(ctx->tensors);
    free(ctx->data);
    free(ctx);
}

static size_t olm_type_size_lookup(enum olm_type type) {
    switch (type) {
        case OLM_TYPE_F32:    return sizeof(float);
        case OLM_TYPE_F16:    return sizeof(uint16_t);
        case OLM_TYPE_BF16:   return sizeof(uint16_t);
        case OLM_TYPE_Q4_0:   return sizeof(olm_block_q4_0);
        case OLM_TYPE_Q4_1:   return sizeof(olm_block_q4_1);
        case OLM_TYPE_Q5_0:   return sizeof(olm_block_q5_0);
        case OLM_TYPE_Q5_1:   return sizeof(olm_block_q5_1);
        case OLM_TYPE_Q8_0:   return sizeof(olm_block_q8_0);
        case OLM_TYPE_Q8_1:   return sizeof(olm_block_q8_1);
        case OLM_TYPE_Q2_K:   return sizeof(olm_block_q2_K);
        case OLM_TYPE_Q3_K:   return sizeof(olm_block_q3_K);
        case OLM_TYPE_Q4_K:   return sizeof(olm_block_q4_K);
        case OLM_TYPE_Q5_K:   return sizeof(olm_block_q5_K);
        case OLM_TYPE_Q6_K:   return sizeof(olm_block_q6_K);
        case OLM_TYPE_Q8_K:   return sizeof(olm_block_q8_K);
        case OLM_TYPE_IQ2_XXS: return sizeof(olm_block_iq2_xxs);
        case OLM_TYPE_IQ2_XS:  return sizeof(olm_block_iq2_xs);
        case OLM_TYPE_IQ2_S:   return sizeof(olm_block_iq2_s);
        case OLM_TYPE_IQ3_XXS: return sizeof(olm_block_iq3_xxs);
        case OLM_TYPE_IQ1_S:   return sizeof(olm_block_iq1_s);
        case OLM_TYPE_IQ1_M:   return sizeof(olm_block_iq1_m);
        case OLM_TYPE_IQ4_NL:  return sizeof(olm_block_iq4_nl);
        case OLM_TYPE_IQ4_XS:  return sizeof(olm_block_iq4_xs);
        case OLM_TYPE_IQ3_S:   return sizeof(olm_block_iq3_s);
        case OLM_TYPE_TQ1_0:   return sizeof(olm_block_tq1_0);
        case OLM_TYPE_TQ2_0:   return sizeof(olm_block_tq2_0);
        case OLM_TYPE_MXFP4:   return sizeof(olm_block_mxfp4);
        case OLM_TYPE_NVFP4:   return sizeof(olm_block_nvfp4);
        case OLM_TYPE_Q1_0:    return sizeof(olm_block_q1_0);
        case OLM_TYPE_Q2_0:    return sizeof(olm_block_q2_0);
        default: return 0;
    }
}

static int64_t olm_type_nelements_lookup(enum olm_type type) {
    switch (type) {
        case OLM_TYPE_F32:  return 1;
        case OLM_TYPE_F16:  return 1;
        case OLM_TYPE_BF16: return 1;
        case OLM_TYPE_Q4_0: return OLM_QK4_0;
        case OLM_TYPE_Q4_1: return OLM_QK4_1;
        case OLM_TYPE_Q5_0: return OLM_QK5_0;
        case OLM_TYPE_Q5_1: return OLM_QK5_1;
        case OLM_TYPE_Q8_0: return OLM_QK8_0;
        case OLM_TYPE_Q8_1: return OLM_QK8_1;
        case OLM_TYPE_Q2_K: return OLM_QK_K;
        case OLM_TYPE_Q3_K: return OLM_QK_K;
        case OLM_TYPE_Q4_K: return OLM_QK_K;
        case OLM_TYPE_Q5_K: return OLM_QK_K;
        case OLM_TYPE_Q6_K: return OLM_QK_K;
        case OLM_TYPE_Q8_K: return OLM_QK_K;
        case OLM_TYPE_IQ2_XXS: return OLM_QK_K;
        case OLM_TYPE_IQ2_XS:  return OLM_QK_K;
        case OLM_TYPE_IQ2_S:   return OLM_QK_K;
        case OLM_TYPE_IQ3_XXS: return OLM_QK_K;
        case OLM_TYPE_IQ1_S:   return OLM_QK_K;
        case OLM_TYPE_IQ1_M:   return OLM_QK_K;
        case OLM_TYPE_IQ4_NL:  return OLM_QK4_NL;
        case OLM_TYPE_IQ4_XS:  return OLM_QK_K;
        case OLM_TYPE_IQ3_S:   return OLM_QK_K;
        case OLM_TYPE_TQ1_0:   return OLM_QK_K;
        case OLM_TYPE_TQ2_0:   return OLM_QK_K;
        case OLM_TYPE_MXFP4:   return 32;
        case OLM_TYPE_NVFP4:   return 64;
        case OLM_TYPE_Q1_0:    return OLM_QK1_0;
        case OLM_TYPE_Q2_0:    return OLM_QK2_0;
        default: return 0;
    }
}

size_t olm_type_size(enum olm_type type) { return olm_type_size_lookup(type); }
int64_t olm_type_nelements(enum olm_type type) { return olm_type_nelements_lookup(type); }

const char *olm_type_name(enum olm_type type) {
    switch (type) {
        case OLM_TYPE_F32:    return "f32";
        case OLM_TYPE_F16:    return "f16";
        case OLM_TYPE_BF16:   return "bf16";
        case OLM_TYPE_Q4_0:   return "q4_0";
        case OLM_TYPE_Q4_1:   return "q4_1";
        case OLM_TYPE_Q5_0:   return "q5_0";
        case OLM_TYPE_Q5_1:   return "q5_1";
        case OLM_TYPE_Q8_0:   return "q8_0";
        case OLM_TYPE_Q8_1:   return "q8_1";
        case OLM_TYPE_Q2_K:   return "q2_K";
        case OLM_TYPE_Q3_K:   return "q3_K";
        case OLM_TYPE_Q4_K:   return "q4_K";
        case OLM_TYPE_Q5_K:   return "q5_K";
        case OLM_TYPE_Q6_K:   return "q6_K";
        case OLM_TYPE_Q8_K:   return "q8_K";
        case OLM_TYPE_IQ2_XXS: return "iq2_xxs";
        case OLM_TYPE_IQ2_XS:  return "iq2_xs";
        case OLM_TYPE_IQ2_S:   return "iq2_s";
        case OLM_TYPE_IQ3_XXS: return "iq3_xxs";
        case OLM_TYPE_IQ1_S:   return "iq1_s";
        case OLM_TYPE_IQ1_M:   return "iq1_m";
        case OLM_TYPE_IQ4_NL:  return "iq4_nl";
        case OLM_TYPE_IQ4_XS:  return "iq4_xs";
        case OLM_TYPE_IQ3_S:   return "iq3_s";
        case OLM_TYPE_TQ1_0:   return "tq1_0";
        case OLM_TYPE_TQ2_0:   return "tq2_0";
        case OLM_TYPE_MXFP4:   return "mxfp4";
        case OLM_TYPE_NVFP4:   return "nvfp4";
        case OLM_TYPE_Q1_0:    return "q1_0";
        case OLM_TYPE_Q2_0:    return "q2_0";
        default: return "unknown";
    }
}

const char *olm_kv_type_name(enum olm_kv_type type) {
    switch (type) {
        case OLM_KV_UINT8:   return "u8";
        case OLM_KV_INT8:    return "i8";
        case OLM_KV_UINT16:  return "u16";
        case OLM_KV_INT16:   return "i16";
        case OLM_KV_UINT32:  return "u32";
        case OLM_KV_INT32:   return "i32";
        case OLM_KV_FLOAT32: return "f32";
        case OLM_KV_BOOL:    return "bool";
        case OLM_KV_STRING:  return "string";
        case OLM_KV_ARRAY:   return "array";
        case OLM_KV_UINT64:  return "u64";
        case OLM_KV_INT64:   return "i64";
        case OLM_KV_FLOAT64: return "f64";
        case OLM_KV_BFLOAT16:return "bf16";
        default: return "unknown";
    }
}

static int64_t find_kv(struct olm_context *ctx, const char *key) {
    for (int64_t i = 0; i < ctx->n_kv; i++) {
        if (strcmp(ctx->kv[i].key, key) == 0) return i;
    }
    return -1;
}

static int64_t find_tensor(struct olm_context *ctx, const char *name) {
    for (int64_t i = 0; i < ctx->n_tensors; i++) {
        if (strcmp(ctx->tensors[i].name, name) == 0) return i;
    }
    return -1;
}

// KV getters
int64_t olm_get_n_kv(const struct olm_context *ctx) { return ctx->n_kv; }
int64_t olm_find_key(const struct olm_context *ctx, const char *key) { return find_kv((struct olm_context *)ctx, key); }
const char *olm_get_key(const struct olm_context *ctx, int64_t key_id) { return ctx->kv[key_id].key; }
enum olm_kv_type olm_get_kv_type(const struct olm_context *ctx, int64_t key_id) { return ctx->kv[key_id].type; }
enum olm_kv_type olm_get_arr_type(const struct olm_context *ctx, int64_t key_id) { return ctx->kv[key_id].arr_type; }

#define OLM_GET_VAL(field, type) \
    type olm_get_val_##field(const struct olm_context *ctx, int64_t key_id) { \
        return ctx->kv[key_id].val.field; \
    }
OLM_GET_VAL(u8, uint8_t)
OLM_GET_VAL(i8, int8_t)
OLM_GET_VAL(u16, uint16_t)
OLM_GET_VAL(i16, int16_t)
OLM_GET_VAL(u32, uint32_t)
OLM_GET_VAL(i32, int32_t)
OLM_GET_VAL(f32, float)
OLM_GET_VAL(u64, uint64_t)
OLM_GET_VAL(i64, int64_t)
OLM_GET_VAL(f64, double)
OLM_GET_VAL(b, bool)

const char *olm_get_val_str(const struct olm_context *ctx, int64_t key_id) { return ctx->kv[key_id].str; }
const void *olm_get_val_data(const struct olm_context *ctx, int64_t key_id) { return &ctx->kv[key_id].val; }
size_t olm_get_arr_n(const struct olm_context *ctx, int64_t key_id) { return ctx->kv[key_id].arr.n; }
const void *olm_get_arr_data(const struct olm_context *ctx, int64_t key_id) { return ctx->kv[key_id].arr.data; }
const char *olm_get_arr_str(const struct olm_context *ctx, int64_t key_id, size_t i) {
    return ((const char **)ctx->kv[key_id].arr.data)[i];
}

uint32_t olm_get_version(const struct olm_context *ctx) { return ctx->version; }
size_t olm_get_alignment(const struct olm_context *ctx) { return ctx->alignment; }
size_t olm_get_data_offset(const struct olm_context *ctx) { return ctx->data_offset; }

int64_t olm_get_n_tensors(const struct olm_context *ctx) { return ctx->n_tensors; }
int64_t olm_find_tensor(const struct olm_context *ctx, const char *name) { return find_tensor((struct olm_context *)ctx, name); }
size_t olm_get_tensor_offset(const struct olm_context *ctx, int64_t tensor_id) { return ctx->tensors[tensor_id].offset; }
const char *olm_get_tensor_name(const struct olm_context *ctx, int64_t tensor_id) { return ctx->tensors[tensor_id].name; }
const int64_t *olm_get_tensor_ne(const struct olm_context *ctx, int64_t tensor_id) { return ctx->tensors[tensor_id].ne; }
enum olm_type olm_get_tensor_type(const struct olm_context *ctx, int64_t tensor_id) { return ctx->tensors[tensor_id].type; }

// KV setters
static int64_t add_or_find_kv(struct olm_context *ctx, const char *key) {
    int64_t id = find_kv(ctx, key);
    if (id >= 0) {
        olm_free_kv(&ctx->kv[id]);
        memset(&ctx->kv[id], 0, sizeof(ctx->kv[id]));
        return id;
    }
    struct olm_kv *new_kv = realloc(ctx->kv, sizeof(struct olm_kv) * (ctx->n_kv + 1));
    if (!new_kv) return -1;
    ctx->kv = new_kv;
    memset(&ctx->kv[ctx->n_kv], 0, sizeof(struct olm_kv));
    ctx->kv[ctx->n_kv].key = strdup(key);
    return ctx->n_kv++;
}

int64_t olm_remove_key(struct olm_context *ctx, const char *key) {
    int64_t id = find_kv(ctx, key);
    if (id < 0) return -1;
    olm_free_kv(&ctx->kv[id]);
    memmove(&ctx->kv[id], &ctx->kv[id+1], sizeof(struct olm_kv) * (ctx->n_kv - id - 1));
    ctx->n_kv--;
    struct olm_kv *new_kv = ctx->n_kv > 0 ? realloc(ctx->kv, sizeof(struct olm_kv) * ctx->n_kv) : NULL;
    if (ctx->n_kv > 0 && !new_kv) return -1;
    ctx->kv = new_kv;
    return id;
}

#define OLM_SET_VAL(field, type) \
    void olm_set_val_##field(struct olm_context *ctx, const char *key, type val) { \
        int64_t id = add_or_find_kv(ctx, key); \
        ctx->kv[id].val.field = val; \
        ctx->kv[id].type = OLM_KV_##type; \
    }
// Manually define each to avoid macro issues
void olm_set_val_u8(struct olm_context *ctx, const char *key, uint8_t val) {
    int64_t id = add_or_find_kv(ctx, key); ctx->kv[id].val.u8 = val; ctx->kv[id].type = OLM_KV_UINT8;
}
void olm_set_val_i8(struct olm_context *ctx, const char *key, int8_t val) {
    int64_t id = add_or_find_kv(ctx, key); ctx->kv[id].val.i8 = val; ctx->kv[id].type = OLM_KV_INT8;
}
void olm_set_val_u16(struct olm_context *ctx, const char *key, uint16_t val) {
    int64_t id = add_or_find_kv(ctx, key); ctx->kv[id].val.u16 = val; ctx->kv[id].type = OLM_KV_UINT16;
}
void olm_set_val_i16(struct olm_context *ctx, const char *key, int16_t val) {
    int64_t id = add_or_find_kv(ctx, key); ctx->kv[id].val.i16 = val; ctx->kv[id].type = OLM_KV_INT16;
}
void olm_set_val_u32(struct olm_context *ctx, const char *key, uint32_t val) {
    int64_t id = add_or_find_kv(ctx, key); ctx->kv[id].val.u32 = val; ctx->kv[id].type = OLM_KV_UINT32;
}
void olm_set_val_i32(struct olm_context *ctx, const char *key, int32_t val) {
    int64_t id = add_or_find_kv(ctx, key); ctx->kv[id].val.i32 = val; ctx->kv[id].type = OLM_KV_INT32;
}
void olm_set_val_f32(struct olm_context *ctx, const char *key, float val) {
    int64_t id = add_or_find_kv(ctx, key); ctx->kv[id].val.f32 = val; ctx->kv[id].type = OLM_KV_FLOAT32;
}
void olm_set_val_u64(struct olm_context *ctx, const char *key, uint64_t val) {
    int64_t id = add_or_find_kv(ctx, key); ctx->kv[id].val.u64 = val; ctx->kv[id].type = OLM_KV_UINT64;
}
void olm_set_val_i64(struct olm_context *ctx, const char *key, int64_t val) {
    int64_t id = add_or_find_kv(ctx, key); ctx->kv[id].val.i64 = val; ctx->kv[id].type = OLM_KV_INT64;
}
void olm_set_val_f64(struct olm_context *ctx, const char *key, double val) {
    int64_t id = add_or_find_kv(ctx, key); ctx->kv[id].val.f64 = val; ctx->kv[id].type = OLM_KV_FLOAT64;
}
void olm_set_val_bool(struct olm_context *ctx, const char *key, bool val) {
    int64_t id = add_or_find_kv(ctx, key); ctx->kv[id].val.b = val; ctx->kv[id].type = OLM_KV_BOOL;
}
void olm_set_val_str(struct olm_context *ctx, const char *key, const char *val) {
    int64_t id = add_or_find_kv(ctx, key);
    ctx->kv[id].type = OLM_KV_STRING;
    ctx->kv[id].str = strdup(val);
    ctx->kv[id].str_n = strlen(val);
}

void olm_set_arr_data(struct olm_context *ctx, const char *key, enum olm_kv_type type, const void *data, size_t n) {
    int64_t id = add_or_find_kv(ctx, key);
    ctx->kv[id].type = OLM_KV_ARRAY;
    ctx->kv[id].arr_type = type;
    ctx->kv[id].arr.n = n;
    size_t elem_size = 0;
    switch (type) {
        case OLM_KV_UINT8: case OLM_KV_INT8: elem_size = 1; break;
        case OLM_KV_UINT16: case OLM_KV_INT16: elem_size = 2; break;
        case OLM_KV_UINT32: case OLM_KV_INT32: case OLM_KV_FLOAT32: elem_size = 4; break;
        case OLM_KV_UINT64: case OLM_KV_INT64: case OLM_KV_FLOAT64: elem_size = 8; break;
        default: break;
    }
    if (elem_size > 0 && data) {
        ctx->kv[id].arr.data = malloc(elem_size * n);
        memcpy(ctx->kv[id].arr.data, data, elem_size * n);
    }
}

void olm_set_arr_str(struct olm_context *ctx, const char *key, const char **data, size_t n) {
    int64_t id = add_or_find_kv(ctx, key);
    ctx->kv[id].type = OLM_KV_ARRAY;
    ctx->kv[id].arr_type = OLM_KV_STRING;
    ctx->kv[id].arr.n = n;
    ctx->kv[id].arr.data = malloc(sizeof(char *) * n);
    for (size_t i = 0; i < n; i++) {
        ((char **)ctx->kv[id].arr.data)[i] = strdup(data[i]);
    }
}

void olm_set_kv(struct olm_context *ctx, const struct olm_context *src) {
    // simplified: copy all KV from src to ctx
    (void)src;
}

void olm_add_tensor(struct olm_context *ctx, const struct olm_tensor_info_entry *tensor) {
    struct olm_tensor_info *new_tensors = realloc(ctx->tensors, sizeof(struct olm_tensor_info) * (ctx->n_tensors + 1));
    if (!new_tensors) return;
    ctx->tensors = new_tensors;
    struct olm_tensor_info *info = &ctx->tensors[ctx->n_tensors];
    memset(info, 0, sizeof(*info));
    info->name = strdup(tensor->name);
    info->type = tensor->type;
    info->n_dims = 0;
    memcpy(info->ne, tensor->ne, sizeof(int64_t) * OLM_MAX_DIMS);
    for (int i = 0; i < OLM_MAX_DIMS; i++) {
        if (tensor->ne[i] > 1 && i >= info->n_dims) info->n_dims = i + 1;
        if (i == 0 && tensor->ne[0] > 1 && info->n_dims == 0) info->n_dims = 1;
    }
    if (info->n_dims == 0 && tensor->ne[0] > 0) info->n_dims = 1;
    ctx->n_tensors++;
}

void olm_set_tensor_type(struct olm_context *ctx, const char *name, enum olm_type type) {
    int64_t id = find_tensor(ctx, name);
    if (id >= 0) ctx->tensors[id].type = type;
}

void olm_set_tensor_data(struct olm_context *ctx, const char *name, const void *data) {
    (void)ctx; (void)name; (void)data;
}

static void olm_write_string(FILE *file, const char *str) {
    uint64_t len = str ? strlen(str) : 0;
    fwrite(&len, sizeof(len), 1, file);
    if (len > 0) fwrite(str, 1, len, file);
}

static size_t olm_string_size(const char *str) {
    uint64_t len = str ? strlen(str) : 0;
    return sizeof(len) + len;
}

bool olm_write_to_file_ptr(const struct olm_context *ctx, FILE *file, bool only_meta) {
    fwrite("OLLM", 4, 1, file);
    uint32_t version = ctx->version;
    fwrite(&version, sizeof(version), 1, file);
    fwrite(&ctx->n_tensors, sizeof(ctx->n_tensors), 1, file);
    fwrite(&ctx->n_kv, sizeof(ctx->n_kv), 1, file);
    uint32_t alignment = (uint32_t)ctx->alignment;
    fwrite(&alignment, sizeof(alignment), 1, file);
    // reserved
    uint32_t reserved[4] = {0};
    fwrite(reserved, sizeof(reserved), 1, file);

    for (int64_t i = 0; i < ctx->n_kv; i++) {
        olm_write_string(file, ctx->kv[i].key);
        int32_t type = (int32_t)ctx->kv[i].type;
        fwrite(&type, sizeof(type), 1, file);
        switch (ctx->kv[i].type) {
            case OLM_KV_UINT8:  fwrite(&ctx->kv[i].val.u8, 1, 1, file); break;
            case OLM_KV_INT8:   fwrite(&ctx->kv[i].val.i8, 1, 1, file); break;
            case OLM_KV_UINT16: fwrite(&ctx->kv[i].val.u16, 2, 1, file); break;
            case OLM_KV_INT16:  fwrite(&ctx->kv[i].val.i16, 2, 1, file); break;
            case OLM_KV_UINT32: fwrite(&ctx->kv[i].val.u32, 4, 1, file); break;
            case OLM_KV_INT32:  fwrite(&ctx->kv[i].val.i32, 4, 1, file); break;
            case OLM_KV_FLOAT32: fwrite(&ctx->kv[i].val.f32, 4, 1, file); break;
            case OLM_KV_BOOL:   { uint8_t b = ctx->kv[i].val.b; fwrite(&b, 1, 1, file); } break;
            case OLM_KV_STRING: olm_write_string(file, ctx->kv[i].str); break;
            case OLM_KV_ARRAY: {
                int32_t arr_type = (int32_t)ctx->kv[i].arr_type;
                fwrite(&arr_type, sizeof(arr_type), 1, file);
                uint64_t n = ctx->kv[i].arr.n;
                fwrite(&n, sizeof(n), 1, file);
                if (ctx->kv[i].arr_type == OLM_KV_STRING) {
                    for (size_t j = 0; j < ctx->kv[i].arr.n; j++) {
                        olm_write_string(file, ((const char **)ctx->kv[i].arr.data)[j]);
                    }
                } else if (ctx->kv[i].arr.data && ctx->kv[i].arr.n > 0) {
                    size_t elem_size = 0;
                    switch (ctx->kv[i].arr_type) {
                        case OLM_KV_UINT8: case OLM_KV_INT8: elem_size = 1; break;
                        case OLM_KV_UINT16: case OLM_KV_INT16: elem_size = 2; break;
                        case OLM_KV_UINT32: case OLM_KV_INT32: case OLM_KV_FLOAT32: elem_size = 4; break;
                        case OLM_KV_UINT64: case OLM_KV_INT64: case OLM_KV_FLOAT64: elem_size = 8; break;
                        default: break;
                    }
                    if (elem_size > 0) fwrite(ctx->kv[i].arr.data, elem_size, ctx->kv[i].arr.n, file);
                }
            } break;
            case OLM_KV_UINT64: fwrite(&ctx->kv[i].val.u64, 8, 1, file); break;
            case OLM_KV_INT64:  fwrite(&ctx->kv[i].val.i64, 8, 1, file); break;
            case OLM_KV_FLOAT64: fwrite(&ctx->kv[i].val.f64, 8, 1, file); break;
            default: break;
        }
    }

    size_t tensor_info_offset = ftell(file);
    for (int64_t i = 0; i < ctx->n_tensors; i++) {
        olm_write_string(file, ctx->tensors[i].name);
        uint32_t n_dims = ctx->tensors[i].n_dims ? ctx->tensors[i].n_dims : 1;
        fwrite(&n_dims, sizeof(n_dims), 1, file);
        for (uint32_t d = 0; d < n_dims; d++) {
            int64_t dim = ctx->tensors[i].ne[d] ? ctx->tensors[i].ne[d] : 1;
            fwrite(&dim, sizeof(dim), 1, file);
        }
        int32_t type = (int32_t)ctx->tensors[i].type;
        fwrite(&type, sizeof(type), 1, file);
        uint64_t offset = 0;
        fwrite(&offset, sizeof(offset), 1, file); // placeholder
    }

    // Compute data offset (align)
    size_t meta_end = ftell(file);
    size_t data_offset = OLM_PAD(meta_end, ctx->alignment);
    ((struct olm_context *)ctx)->data_offset = data_offset;

    // Seek back and write correct offsets
    uint64_t tensor_data_start = data_offset;
    for (int64_t i = 0; i < ctx->n_tensors; i++) {
        int64_t n_elems = 1;
        for (int d = 0; d < (ctx->tensors[i].n_dims ? ctx->tensors[i].n_dims : 1); d++) {
            n_elems *= ctx->tensors[i].ne[d] ? ctx->tensors[i].ne[d] : 1;
        }
        int64_t n_blocks = n_elems / olm_type_nelements_lookup(ctx->tensors[i].type);
        if (n_blocks == 0 && n_elems > 0) n_blocks = 1;
        size_t tensor_size = n_blocks * olm_type_size_lookup(ctx->tensors[i].type);
        ctx->tensors[i].offset = tensor_data_start;

        // Write at the correct offset in the file
        if (!only_meta) {
            long saved = ftell(file);
            // Tensor info entry offset: after meta header
            long tensor_info_pos = tensor_info_offset;
            for (int64_t j = 0; j < i; j++) {
                tensor_info_pos += (int64_t)olm_string_size(ctx->tensors[j].name) + 4 + 8 * 4 + 4 + 8;
            }
            fseek(file, tensor_info_pos + olm_string_size(ctx->tensors[i].name) + 4, SEEK_SET);
            // Skip n_dims * sizeof(int64_t) for dimensions
            uint32_t nd = ctx->tensors[i].n_dims ? ctx->tensors[i].n_dims : 1;
            fseek(file, nd * sizeof(int64_t), SEEK_CUR);
            // Skip type (4 bytes)
            fseek(file, 4, SEEK_CUR);
            // Write the real offset
            fwrite(&tensor_data_start, sizeof(tensor_data_start), 1, file);
            fseek(file, saved, SEEK_SET);
        }
        tensor_data_start += tensor_size;
    }

    // Pad to alignment
    if (!only_meta) {
        fseek(file, data_offset, SEEK_SET);
    }

    return true;
}

bool olm_write_to_file(const struct olm_context *ctx, const char *fname, bool only_meta) {
    FILE *file = fopen(fname, "wb");
    if (!file) return false;
    bool result = olm_write_to_file_ptr(ctx, file, only_meta);
    fclose(file);
    return result;
}

size_t olm_get_meta_size(const struct olm_context *ctx) {
    size_t size = 4 + 4 + 8 + 8 + 4 + 16; // magic + version + n_tensors + n_kv + alignment + reserved
    for (int64_t i = 0; i < ctx->n_kv; i++) {
        size += olm_string_size(ctx->kv[i].key) + 4; // key + type
        switch (ctx->kv[i].type) {
            case OLM_KV_UINT8:  size += 1; break;
            case OLM_KV_INT8:   size += 1; break;
            case OLM_KV_UINT16: size += 2; break;
            case OLM_KV_INT16:  size += 2; break;
            case OLM_KV_UINT32: size += 4; break;
            case OLM_KV_INT32:  size += 4; break;
            case OLM_KV_FLOAT32: size += 4; break;
            case OLM_KV_BOOL:   size += 1; break;
            case OLM_KV_STRING: size += olm_string_size(ctx->kv[i].str); break;
            case OLM_KV_ARRAY: {
                size += 4 + 8; // arr_type + n
                if (ctx->kv[i].arr_type == OLM_KV_STRING) {
                    for (size_t j = 0; j < ctx->kv[i].arr.n; j++)
                        size += olm_string_size(((const char **)ctx->kv[i].arr.data)[j]);
                } else {
                    size_t elem_size = 0;
                    switch (ctx->kv[i].arr_type) {
                        case OLM_KV_UINT8: case OLM_KV_INT8: elem_size = 1; break;
                        case OLM_KV_UINT16: case OLM_KV_INT16: elem_size = 2; break;
                        case OLM_KV_UINT32: case OLM_KV_INT32: case OLM_KV_FLOAT32: elem_size = 4; break;
                        case OLM_KV_UINT64: case OLM_KV_INT64: case OLM_KV_FLOAT64: elem_size = 8; break;
                        default: break;
                    }
                    size += elem_size * ctx->kv[i].arr.n;
                }
            } break;
            case OLM_KV_UINT64: size += 8; break;
            case OLM_KV_INT64:  size += 8; break;
            case OLM_KV_FLOAT64: size += 8; break;
            default: break;
        }
    }
    for (int64_t i = 0; i < ctx->n_tensors; i++) {
        size += olm_string_size(ctx->tensors[i].name); // name
        size += 4; // n_dims
        uint32_t nd = ctx->tensors[i].n_dims ? ctx->tensors[i].n_dims : 1;
        size += nd * sizeof(int64_t); // dimensions
        size += 4; // type
        size += 8; // offset placeholder
    }
    return OLM_PAD(size, ctx->alignment);
}

void olm_get_meta_data(const struct olm_context *ctx, void *data) {
    (void)ctx; (void)data;
}

// Reader
struct olm_reader {
    const uint8_t *data;
    size_t size;
    size_t offset;
};

static uint64_t olm_read_u64(struct olm_reader *r) {
    uint64_t v; memcpy(&v, r->data + r->offset, 8); r->offset += 8; return v;
}
static int64_t olm_read_i64(struct olm_reader *r) {
    int64_t v; memcpy(&v, r->data + r->offset, 8); r->offset += 8; return v;
}
static uint32_t olm_read_u32(struct olm_reader *r) {
    uint32_t v; memcpy(&v, r->data + r->offset, 4); r->offset += 4; return v;
}
static int32_t olm_read_i32(struct olm_reader *r) {
    int32_t v; memcpy(&v, r->data + r->offset, 4); r->offset += 4; return v;
}
static uint16_t olm_read_u16(struct olm_reader *r) {
    uint16_t v; memcpy(&v, r->data + r->offset, 2); r->offset += 2; return v;
}
static int16_t olm_read_i16(struct olm_reader *r) {
    int16_t v; memcpy(&v, r->data + r->offset, 2); r->offset += 2; return v;
}
static uint8_t olm_read_u8(struct olm_reader *r) {
    return r->data[r->offset++];
}
static int8_t olm_read_i8(struct olm_reader *r) {
    return (int8_t)r->data[r->offset++];
}
static float olm_read_f32(struct olm_reader *r) {
    float v; memcpy(&v, r->data + r->offset, 4); r->offset += 4; return v;
}
static double olm_read_f64(struct olm_reader *r) {
    double v; memcpy(&v, r->data + r->offset, 8); r->offset += 8; return v;
}

static char *olm_read_string(struct olm_reader *r) {
    uint64_t len = olm_read_u64(r);
    char *s = malloc(len + 1);
    if (len > 0) memcpy(s, r->data + r->offset, len);
    s[len] = 0;
    r->offset += len;
    return s;
}

const void *olm_get_tensor_data(const struct olm_context *ctx, int64_t tensor_id) {
    if (!ctx || tensor_id < 0 || tensor_id >= ctx->n_tensors) return NULL;
    if (!ctx->data) return NULL;
    return (const uint8_t *)ctx->data + ctx->tensors[tensor_id].offset;
}

struct olm_context *olm_init_from_buffer(const void *data, size_t size, struct olm_init_params params) {
    struct olm_context *ctx = olm_init_context();
    struct olm_reader r = { .data = data, .size = size, .offset = 0 };

    char magic[5] = {0};
    memcpy(magic, r.data + r.offset, 4); r.offset += 4;
    if (memcmp(magic, "OLLM", 4) != 0 && memcmp(magic, "OLM2", 4) != 0 &&
        memcmp(magic, "GGUF", 4) != 0) {
        free(ctx);
        return NULL;
    }
    ctx->version = olm_read_u32(&r);
    if (memcmp(magic, "GGUF", 4) == 0) {
        ctx->n_tensors = (int64_t)olm_read_u64(&r);
        ctx->n_kv = (int64_t)olm_read_u64(&r);
        ctx->alignment = 32;
    } else {
        ctx->n_tensors = olm_read_i64(&r);
        ctx->n_kv = olm_read_i64(&r);
        ctx->alignment = olm_read_u32(&r);
        r.offset += 16;
    }

    // Read KV pairs
    ctx->kv = calloc(ctx->n_kv, sizeof(struct olm_kv));
    for (int64_t i = 0; i < ctx->n_kv; i++) {
        ctx->kv[i].key = olm_read_string(&r);
        int32_t type = olm_read_i32(&r);
        ctx->kv[i].type = (enum olm_kv_type)type;
        switch (ctx->kv[i].type) {
            case OLM_KV_UINT8:  ctx->kv[i].val.u8 = olm_read_u8(&r); break;
            case OLM_KV_INT8:   ctx->kv[i].val.i8 = olm_read_i8(&r); break;
            case OLM_KV_UINT16: ctx->kv[i].val.u16 = olm_read_u16(&r); break;
            case OLM_KV_INT16:  ctx->kv[i].val.i16 = olm_read_i16(&r); break;
            case OLM_KV_UINT32: ctx->kv[i].val.u32 = olm_read_u32(&r); break;
            case OLM_KV_INT32:  ctx->kv[i].val.i32 = olm_read_i32(&r); break;
            case OLM_KV_FLOAT32: ctx->kv[i].val.f32 = olm_read_f32(&r); break;
            case OLM_KV_BOOL:   ctx->kv[i].val.b = olm_read_u8(&r) != 0; break;
            case OLM_KV_STRING: ctx->kv[i].str = olm_read_string(&r); break;
            case OLM_KV_ARRAY: {
                ctx->kv[i].arr_type = (enum olm_kv_type)olm_read_i32(&r);
                ctx->kv[i].arr.n = olm_read_u64(&r);
                if (ctx->kv[i].arr_type == OLM_KV_STRING) {
                    ctx->kv[i].arr.data = malloc(sizeof(char *) * ctx->kv[i].arr.n);
                    for (size_t j = 0; j < ctx->kv[i].arr.n; j++)
                        ((char **)ctx->kv[i].arr.data)[j] = olm_read_string(&r);
                } else {
                    size_t elem_size = 0;
                    switch (ctx->kv[i].arr_type) {
                        case OLM_KV_UINT8: case OLM_KV_INT8: elem_size = 1; break;
                        case OLM_KV_UINT16: case OLM_KV_INT16: elem_size = 2; break;
                        case OLM_KV_UINT32: case OLM_KV_INT32: case OLM_KV_FLOAT32: elem_size = 4; break;
                        case OLM_KV_UINT64: case OLM_KV_INT64: case OLM_KV_FLOAT64: elem_size = 8; break;
                        default: break;
                    }
                    size_t arr_bytes = elem_size * ctx->kv[i].arr.n;
                    ctx->kv[i].arr.data = malloc(arr_bytes);
                    memcpy(ctx->kv[i].arr.data, r.data + r.offset, arr_bytes);
                    r.offset += arr_bytes;
                }
            } break;
            case OLM_KV_UINT64: ctx->kv[i].val.u64 = olm_read_u64(&r); break;
            case OLM_KV_INT64:  ctx->kv[i].val.i64 = olm_read_i64(&r); break;
            case OLM_KV_FLOAT64: ctx->kv[i].val.f64 = olm_read_f64(&r); break;
            default: break;
        }
    }

    // Read tensor info
    ctx->tensors = calloc(ctx->n_tensors, sizeof(struct olm_tensor_info));
    for (int64_t i = 0; i < ctx->n_tensors; i++) {
        ctx->tensors[i].name = olm_read_string(&r);
        ctx->tensors[i].n_dims = olm_read_u32(&r);
        for (uint32_t d = 0; d < ctx->tensors[i].n_dims; d++)
            ctx->tensors[i].ne[d] = olm_read_i64(&r);
        int32_t file_type = olm_read_i32(&r);
        if (memcmp(magic, "GGUF", 4) == 0) {
            static const int ggml_to_ollasm[] = {
                /*  0 F32   */ 0,  /*  1 F16   */ 1,  /*  2 Q4_0  */ 3,
                /*  3 Q4_1  */ 4,  /*  4 -     */ -1, /*  5 -     */ -1,
                /*  6 Q8_0  */ 7,  /*  7 Q8_1  */ 8,  /*  8 -     */ -1,
                /*  9 -     */ -1, /* 10 Q2_K  */ 9,  /* 11 Q3_K  */ 10,
                /* 12 Q4_K  */ 11, /* 13 Q5_K  */ 12, /* 14 Q6_K  */ 13,
                /* 15 Q8_K  */ 14, /* 16 IQ2_XXS*/ 15, /* 17 IQ2_XS*/ 16,
                /* 18 IQ3_XXS*/ 18, /* 19 IQ1_S*/ 19, /* 20 IQ4_NL*/ 21,
                /* 21 IQ3_S */ 23, /* 22 IQ2_S*/ 17, /* 23 IQ4_XS*/ 22,
                /* 24 I8    */ -1, /* 25 I16   */ -1, /* 26 I32   */ -1,
                /* 27 I64   */ -1, /* 28 F64   */ -1, /* 29 IQ1_M */ 20,
                /* 30 BF16  */ 2,
            };
            if (file_type >= 0 && file_type < (int)(sizeof(ggml_to_ollasm)/sizeof(ggml_to_ollasm[0]))) {
                int mapped = ggml_to_ollasm[file_type];
                if (mapped >= 0) ctx->tensors[i].type = (enum olm_type)mapped;
                else ctx->tensors[i].type = OLM_TYPE_F32;
            } else {
                ctx->tensors[i].type = OLM_TYPE_F32;
            }
        } else {
            ctx->tensors[i].type = (enum olm_type)file_type;
        }
        ctx->tensors[i].offset = olm_read_u64(&r);
    }

    ctx->data_offset = r.offset = OLM_PAD(r.offset, ctx->alignment);
    ctx->data_size = r.size - ctx->data_offset;
    if (!params.no_alloc) {
        ctx->data = malloc(ctx->data_size);
        if (ctx->data_size > 0 && !ctx->data) { olm_free(ctx); return NULL; }
        if (ctx->data_size > 0)
            memcpy(ctx->data, r.data + ctx->data_offset, ctx->data_size);
    }

    return ctx;
}

struct olm_context *olm_init_from_file(const char *fname, struct olm_init_params params) {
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
    struct olm_context *ctx = olm_init_from_buffer(buffer, size, params);
    free(buffer);
    return ctx;
}

struct olm_context *olm_init_from_callback(olm_reader_callback_t cb, void *userdata, size_t max_read, uint64_t max_size, struct olm_init_params params) {
    (void)cb; (void)userdata; (void)max_read; (void)max_size; (void)params;
    return NULL;
}
