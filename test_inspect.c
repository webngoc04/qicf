#include "ollasm-core/src/core/ollasm-format.h"
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "llama-1b.gguf";
    printf("Inspecting: %s\n", path);

    struct olm_init_params params = {
        .no_alloc = true,
    };

    struct olm_context *ctx = olm_init_from_file(path, params);
    if (!ctx) {
        printf("FAILED to open file\n");
        return 1;
    }

    printf("Version: %u\n", olm_get_version(ctx));
    printf("Tensors: %lld\n", (long long)olm_get_n_tensors(ctx));
    printf("KV pairs: %lld\n", (long long)olm_get_n_kv(ctx));

    // Dump all tensor names
    printf("\nTensors:\n");
    for (int i = 0; i < (int)olm_get_n_tensors(ctx); i++) {
        const char *name = olm_get_tensor_name(ctx, i);
        enum olm_type type = olm_get_tensor_type(ctx, i);
        const int64_t *ne = olm_get_tensor_ne(ctx, i);
        size_t offset = olm_get_tensor_offset(ctx, i);
        int64_t n_elems = ne[0] * ne[1] * ne[2] * ne[3];
        printf("  [%d] %s (type=%d, ne=[%lld,%lld,%lld,%lld], offset=%zu, elems=%lld)\n",
               i, name, type,
               (long long)ne[0], (long long)ne[1], (long long)ne[2], (long long)ne[3],
               offset, (long long)n_elems);
    }

    // Dump architecture from KV
    printf("\nKV metadata:\n");
    for (int i = 0; i < (int)olm_get_n_kv(ctx); i++) {
        const char *key = olm_get_key(ctx, i);
        enum olm_kv_type kt = olm_get_kv_type(ctx, i);
        const char *type_name = olm_kv_type_name(kt);
        printf("  [%d] %s (%s): ", i, key, type_name);
        switch (kt) {
            case OLM_KV_UINT32:
                printf("%u", olm_get_val_u32(ctx, i));
                break;
            case OLM_KV_INT32:
                printf("%d", olm_get_val_i32(ctx, i));
                break;
            case OLM_KV_FLOAT32:
                printf("%f", olm_get_val_f32(ctx, i));
                break;
            case OLM_KV_STRING: {
                const char *s = olm_get_val_str(ctx, i);
                printf("%s", s ? s : "(null)");
                break;
            }
            case OLM_KV_BOOL:
                printf("(bool)");
                break;
            case OLM_KV_UINT64:
                printf("%llu", (unsigned long long)olm_get_val_u64(ctx, i));
                break;
            case OLM_KV_INT64:
                printf("%lld", (long long)olm_get_val_i64(ctx, i));
                break;
            default:
                printf("(unhandled type %d)", kt);
                break;
        }
        printf("\n");
    }

    // Check for specific expected tensors
    const char *targets[] = {
        "token_embd.weight", "output.weight", "output_norm.weight",
        "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.attn_output.weight",
        "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight",
        "blk.0.attn_norm.weight", "blk.0.ffn_norm.weight",
        NULL
    };
    printf("\nLooking for specific tensors:\n");
    for (int t = 0; targets[t]; t++) {
        int64_t idx = olm_find_tensor(ctx, targets[t]);
        printf("  %s: %s (idx=%lld)\n", targets[t],
               idx >= 0 ? "FOUND" : "NOT FOUND", (long long)idx);
    }

    olm_free(ctx);
    return 0;
}
