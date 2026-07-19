#include "ollasm-core/src/core/ollasm-format.h"
#include "ollasm-core/src/core/ollasm-model.h"
#include <stdio.h>

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "llama-1b.gguf";
    printf("Loading model: %s\n", path);

    // First test: just read the GGUF metadata
    struct olm_init_params params = { .no_alloc = true };
    struct olm_context *ctx = olm_init_from_file(path, params);
    if (ctx) {
        printf("GGUF metadata OK! Version=%u, Tensors=%lld, KV=%lld\n",
               olm_get_version(ctx),
               (long long)olm_get_n_tensors(ctx),
               (long long)olm_get_n_kv(ctx));
        olm_free(ctx);
    } else {
        printf("Failed to open GGUF file\n");
    }

    // Second test: load model
    struct olm_model *m = olm_model_load(path);
    if (m) {
        printf("Model loaded!\n");
        printf("  layers=%d, embd=%d, head=%d, head_kv=%d, ctx=%d, vocab=%d\n",
               m->n_layers, m->n_embd, m->n_head, m->n_head_kv, m->n_ctx, m->n_vocab);

        int tokens[] = {1}; // BOS
        float logits[32000];
        int ret = olm_model_eval(m, tokens, 1, 0, logits);
        printf("Eval result: %d\n", ret);
        printf("First 5 logits: %.4f %.4f %.4f %.4f %.4f\n",
               logits[0], logits[1], logits[2], logits[3], logits[4]);

        olm_model_free(m);
    } else {
        printf("Failed to load model with olm_model_load\n");
    }

    return 0;
}
