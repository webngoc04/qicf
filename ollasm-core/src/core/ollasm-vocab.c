#define _GNU_SOURCE
#include "ollasm-vocab.h"
#include "ollasm-format.h"
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <stdio.h>

#define INITIAL_HASH_CAP 4096
#define HASH_LOAD_FACTOR 0.72
#define UTF8_REPLACEMENT 0xFFFD

struct hash_entry {
    char     key[OLM_VOCAB_MAX_TOKEN_SIZE];
    uint32_t value;
    int      taken;
};

struct olm_vocab_impl {
    struct olm_vocab base;
    struct hash_entry *hash_entries;
    int hash_capacity;
    int hash_count;
    int bpe_ranks_capacity;
};

static uint32_t hash_str(const char *s) {
    uint32_t h = 2166136261u;
    while (*s) {
        h ^= (uint8_t)(*s++);
        h *= 16777619u;
    }
    return h;
}

static int hash_table_rehash(struct olm_vocab_impl *impl, int new_cap) {
    struct hash_entry *old = impl->hash_entries;
    int old_cap = impl->hash_capacity;

    impl->hash_entries = calloc((size_t)new_cap, sizeof(struct hash_entry));
    if (!impl->hash_entries) {
        impl->hash_entries = old;
        return -1;
    }
    impl->hash_capacity = new_cap;
    impl->hash_count = 0;

    for (int i = 0; i < old_cap; i++) {
        if (old[i].taken == 1) {
            uint32_t h = hash_str(old[i].key) % (uint32_t)new_cap;
            while (impl->hash_entries[h].taken) {
                h = (h + 1) % (uint32_t)new_cap;
            }
            memcpy(impl->hash_entries[h].key, old[i].key, OLM_VOCAB_MAX_TOKEN_SIZE);
            impl->hash_entries[h].value = old[i].value;
            impl->hash_entries[h].taken = 1;
            impl->hash_count++;
        }
    }
    free(old);
    return 0;
}

static int hash_table_insert(struct olm_vocab_impl *impl, const char *key, uint32_t value) {
    if (impl->hash_count >= (int)((float)impl->hash_capacity * HASH_LOAD_FACTOR)) {
        int new_cap = impl->hash_capacity ? impl->hash_capacity * 2 : INITIAL_HASH_CAP;
        if (hash_table_rehash(impl, new_cap) != 0) return -1;
    }

    uint32_t h = hash_str(key) % (uint32_t)impl->hash_capacity;
    while (impl->hash_entries[h].taken) {
        if (impl->hash_entries[h].taken == 1 &&
            strcmp(impl->hash_entries[h].key, key) == 0) {
            impl->hash_entries[h].value = value;
            return 0;
        }
        h = (h + 1) % (uint32_t)impl->hash_capacity;
    }

    size_t klen = strlen(key);
    if (klen >= OLM_VOCAB_MAX_TOKEN_SIZE) klen = OLM_VOCAB_MAX_TOKEN_SIZE - 1;
    memcpy(impl->hash_entries[h].key, key, klen);
    impl->hash_entries[h].key[klen] = '\0';
    impl->hash_entries[h].value = value;
    impl->hash_entries[h].taken = 1;
    impl->hash_count++;
    return 0;
}

static int hash_table_lookup(const struct olm_vocab_impl *impl, const char *key) {
    if (!impl->hash_entries || impl->hash_capacity == 0) return -1;

    uint32_t h = hash_str(key) % (uint32_t)impl->hash_capacity;
    for (int i = 0; i < impl->hash_capacity; i++) {
        int idx = (int)(((uint32_t)h + (uint32_t)i) % (uint32_t)impl->hash_capacity);
        if (impl->hash_entries[idx].taken == 0) return -1;
        if (impl->hash_entries[idx].taken == 1 &&
            strcmp(impl->hash_entries[idx].key, key) == 0) {
            return (int)impl->hash_entries[idx].value;
        }
    }
    return -1;
}

static int byte_token_value(const char *text) {
    if (text[0] != '<' || text[1] != '0' || text[2] != 'x') return -1;
    if (text[5] != '>') return -1;
    unsigned int uv;
    if (sscanf(text + 3, "%02x", &uv) != 1) return -1;
    int val = (int)uv;
    return val;
}

struct olm_vocab *olm_vocab_init(void) {
    struct olm_vocab_impl *impl = calloc(1, sizeof(*impl));
    if (!impl) return NULL;

    impl->base.type = OLM_VOCAB_NONE;
    impl->base.tokens = NULL;
    impl->base.n_tokens = 0;
    impl->base.capacity = 0;
    impl->base.token_bos = -1;
    impl->base.token_eos = -1;
    impl->base.token_eot = -1;
    impl->base.token_sep = -1;
    impl->base.token_nl = -1;
    impl->base.token_pad = -1;
    impl->base.token_mask = -1;
    impl->base.token_fim_pre = -1;
    impl->base.token_fim_suf = -1;
    impl->base.token_fim_mid = -1;
    impl->base.token_fim_pad = -1;
    impl->base.n_special = 0;
    impl->base.bpe_ranks = NULL;
    impl->base.n_bpe_ranks = 0;
    impl->base.unigram_scores = NULL;
    impl->base.n_unigram_scores = 0;
    impl->base.unigram_min_score = 0.0f;

    impl->hash_entries = calloc(INITIAL_HASH_CAP, sizeof(struct hash_entry));
    if (!impl->hash_entries) {
        free(impl);
        return NULL;
    }
    impl->hash_capacity = INITIAL_HASH_CAP;
    impl->hash_count = 0;
    impl->bpe_ranks_capacity = 0;

    return &impl->base;
}

void olm_vocab_free(struct olm_vocab *vocab) {
    if (!vocab) return;
    struct olm_vocab_impl *impl = (struct olm_vocab_impl *)vocab;
    free(vocab->tokens);
    free(vocab->bpe_ranks);
    free(vocab->unigram_scores);
    free(impl->hash_entries);
    free(impl);
}

int olm_vocab_add_token(struct olm_vocab *vocab, const char *text, float score) {
    if (!vocab || !text) return -1;

    if (vocab->n_tokens >= vocab->capacity) {
        int new_cap = vocab->capacity ? vocab->capacity * 2 : 256;
        struct olm_vocab_token *tmp = realloc(vocab->tokens,
            (size_t)new_cap * sizeof(struct olm_vocab_token));
        if (!tmp) return -1;
        vocab->tokens = tmp;
        vocab->capacity = new_cap;
    }

    int id = vocab->n_tokens;
    struct olm_vocab_token *tok = &vocab->tokens[id];
    tok->id = (uint32_t)id;
    size_t tlen = strlen(text);
    if (tlen >= OLM_VOCAB_MAX_TOKEN_SIZE) tlen = OLM_VOCAB_MAX_TOKEN_SIZE - 1;
    memcpy(tok->text, text, tlen);
    tok->text[tlen] = '\0';
    tok->score = score;
    tok->attr = 0;
    vocab->n_tokens++;

    struct olm_vocab_impl *impl = (struct olm_vocab_impl *)vocab;
    hash_table_insert(impl, tok->text, (uint32_t)id);

    return id;
}

void olm_vocab_set_special(struct olm_vocab *vocab, int32_t id, int which) {
    if (!vocab) return;
    switch (which) {
        case 0:  vocab->token_bos = id; break;
        case 1:  vocab->token_eos = id; break;
        case 2:  vocab->token_eot = id; break;
        case 3:  vocab->token_sep = id; break;
        case 4:  vocab->token_nl  = id; break;
        case 5:  vocab->token_pad = id; break;
        case 6:  vocab->token_mask = id; break;
        case 7:  vocab->token_fim_pre = id; break;
        case 8:  vocab->token_fim_suf = id; break;
        case 9:  vocab->token_fim_mid = id; break;
        case 10: vocab->token_fim_pad = id; break;
    }
}

int olm_vocab_token_bos(const struct olm_vocab *vocab) {
    return vocab ? vocab->token_bos : -1;
}

int olm_vocab_token_eos(const struct olm_vocab *vocab) {
    return vocab ? vocab->token_eos : -1;
}

int olm_vocab_n_tokens(const struct olm_vocab *vocab) {
    return vocab ? vocab->n_tokens : 0;
}

int olm_vocab_find_token(const struct olm_vocab *vocab, const char *text) {
    if (!vocab || !text) return -1;
    const struct olm_vocab_impl *impl = (const struct olm_vocab_impl *)vocab;
    return hash_table_lookup(impl, text);
}

int olm_vocab_id_to_token(const struct olm_vocab *vocab, int id, char *out, int max_len) {
    if (!vocab || !out || max_len <= 0) return -1;
    if (id < 0 || id >= vocab->n_tokens) return -1;
    int len = (int)strlen(vocab->tokens[id].text);
    int copy_len = len < max_len - 1 ? len : max_len - 1;
    memcpy(out, vocab->tokens[id].text, (size_t)copy_len);
    out[copy_len] = '\0';
    return len;
}

bool olm_vocab_add_bpe_rank(struct olm_vocab *vocab, uint32_t a, uint32_t b, int rank) {
    if (!vocab) return false;
    struct olm_vocab_impl *impl = (struct olm_vocab_impl *)vocab;

    for (int i = 0; i < vocab->n_bpe_ranks; i++) {
        if (vocab->bpe_ranks[i].a == a && vocab->bpe_ranks[i].b == b) {
            vocab->bpe_ranks[i].rank = rank;
            return true;
        }
    }

    if (vocab->n_bpe_ranks >= OLM_VOCAB_MAX_BPE_RANKS) return false;

    if (vocab->n_bpe_ranks >= impl->bpe_ranks_capacity) {
        int new_cap = impl->bpe_ranks_capacity ? impl->bpe_ranks_capacity * 2 : 256;
        if (new_cap > OLM_VOCAB_MAX_BPE_RANKS) new_cap = OLM_VOCAB_MAX_BPE_RANKS;
        void *tmp = realloc(vocab->bpe_ranks,
            (size_t)new_cap * sizeof(*vocab->bpe_ranks));
        if (!tmp) return false;
        vocab->bpe_ranks = tmp;
        impl->bpe_ranks_capacity = new_cap;
    }

    int idx = vocab->n_bpe_ranks;
    vocab->bpe_ranks[idx].a = a;
    vocab->bpe_ranks[idx].b = b;
    vocab->bpe_ranks[idx].rank = rank;
    vocab->n_bpe_ranks++;
    return true;
}

// Simplified GPT-2 pre-tokenizer: splits text into pieces preserving leading whitespace
static int gpt2_pretokenize(const char *text, char ***out_pieces) {
    int len = (int)strlen(text);
    int max_pieces = len > 0 ? len : 1;
    char **pieces = malloc((size_t)max_pieces * sizeof(char *));
    if (!pieces) return -1;
    int n = 0;
    int pos = 0;

    while (pos < len && n < max_pieces) {
        int space_start = pos;
        while (pos < len && isspace((unsigned char)text[pos])) pos++;
        int space_len = pos - space_start;

        if (pos >= len) {
            if (space_len > 0) {
                pieces[n] = malloc((size_t)space_len + 1);
                if (!pieces[n]) goto cleanup;
                memcpy(pieces[n], text + space_start, (size_t)space_len);
                pieces[n][space_len] = '\0';
                n++;
            }
            break;
        }

        int word_start = space_start;
        while (pos < len && !isspace((unsigned char)text[pos]) && text[pos] != 0) {
            if (text[pos] == '\'' && pos + 1 < len) {
                char next = text[pos + 1];
                if (next == 't' || next == 's' || next == 'm' || next == 'd' ||
                    (next == 'r' && pos + 2 < len && text[pos + 2] == 'e') ||
                    (next == 'v' && pos + 2 < len && text[pos + 2] == 'e') ||
                    (next == 'l' && pos + 2 < len && text[pos + 2] == 'l')) {
                    pos++;
                    continue;
                }
            }
            pos++;
        }

        int word_len = pos - word_start;
        if (word_len > 0) {
            pieces[n] = malloc((size_t)word_len + 1);
            if (!pieces[n]) goto cleanup;
            memcpy(pieces[n], text + word_start, (size_t)word_len);
            pieces[n][word_len] = '\0';
            n++;
        }
    }

    *out_pieces = pieces;
    return n;

cleanup:
    for (int k = 0; k < n; k++) free(pieces[k]);
    free(pieces);
    *out_pieces = NULL;
    return -1;
}

// GPT-2 bytes-to-unicode: map raw byte value to vocabulary token ID
static int gpt2_byte_to_token_id(int byte_val) {
    if (byte_val >= 33 && byte_val <= 126) return byte_val - 33;
    if (byte_val >= 161 && byte_val <= 172) return byte_val - 161 + 94;
    if (byte_val >= 174 && byte_val <= 255) return byte_val - 174 + 106;
    if (byte_val >= 0 && byte_val <= 32) return byte_val + 188;
    if (byte_val >= 127 && byte_val <= 160) return byte_val - 127 + 221;
    if (byte_val == 173) return 255;
    return -1;
}

// Inverse GPT-2 mapping: unicode codepoint -> raw byte
static int gpt2_unicode_to_byte(uint32_t cp) {
    if (cp >= 0x21 && cp <= 0x7E) return (int)cp;
    if (cp >= 0xA1 && cp <= 0xAC) return (int)cp;
    if (cp >= 0xAE && cp <= 0xFF) return (int)cp;
    if (cp >= 0x100 && cp <= 0x120) return (int)(cp - 0x100);
    if (cp >= 0x121 && cp <= 0x142) return (int)(cp - 0x121 + 127);
    if (cp == 0x143) return 173;
    return -1;
}

int olm_vocab_encode_bpe(const struct olm_vocab *vocab, const char *text,
                          int32_t *output, int max_tokens) {
    if (!vocab || !text || !output || max_tokens <= 0) return -1;

    int text_len = (int)strlen(text);
    if (text_len == 0) return 0;

    char **pieces = NULL;
    int n_pieces = gpt2_pretokenize(text, &pieces);
    if (n_pieces <= 0) return 0;

    int out_n = 0;

    for (int p = 0; p < n_pieces && out_n < max_tokens; p++) {
        const char *piece_text = pieces[p];
        int piece_len = (int)strlen(piece_text);

        int cap = piece_len < 64 ? 64 : piece_len;
        uint32_t *ids = malloc((size_t)cap * sizeof(uint32_t));
        if (!ids) { free(pieces); return -1; }
        int n_ids = 0;

        for (int i = 0; i < piece_len; i++) {
            int tid = gpt2_byte_to_token_id((unsigned char)piece_text[i]);
            if (tid < 0 || tid >= vocab->n_tokens) continue;
            if (n_ids >= cap) {
                cap *= 2;
                uint32_t *tmp = realloc(ids, (size_t)cap * sizeof(uint32_t));
                if (!tmp) { free(ids); free(pieces); return -1; }
                ids = tmp;
            }
            ids[n_ids++] = (uint32_t)tid;
        }

        if (n_ids == 0) { free(ids); continue; }

        while (n_ids > 1) {
            int best_rank = 2147483647;
            int best_pos = -1;

            for (int i = 0; i < n_ids - 1; i++) {
                for (int j = 0; j < vocab->n_bpe_ranks; j++) {
                    if (vocab->bpe_ranks[j].a == ids[i] &&
                        vocab->bpe_ranks[j].b == ids[i+1]) {
                        if (vocab->bpe_ranks[j].rank < best_rank) {
                            best_rank = vocab->bpe_ranks[j].rank;
                            best_pos = i;
                        }
                        break;
                    }
                }
            }

            if (best_pos < 0) break;

            const char *ta = vocab->tokens[ids[best_pos]].text;
            const char *tb = vocab->tokens[ids[best_pos + 1]].text;
            char merged[OLM_VOCAB_MAX_TOKEN_SIZE * 2];
            int mlen = snprintf(merged, sizeof(merged), "%s%s", ta, tb);
            if (mlen < 0 || (size_t)mlen >= sizeof(merged)) break;

            int merged_id = olm_vocab_find_token(vocab, merged);
            if (merged_id < 0) break;

            ids[best_pos] = (uint32_t)merged_id;
            for (int k = best_pos + 1; k < n_ids - 1; k++) {
                ids[k] = ids[k + 1];
            }
            n_ids--;
        }

        int to_copy = n_ids < (max_tokens - out_n) ? n_ids : (max_tokens - out_n);
        for (int i = 0; i < to_copy; i++) {
            output[out_n++] = (int32_t)ids[i];
        }
        free(ids);
    }

    for (int k = 0; k < n_pieces; k++) free(pieces[k]);
    free(pieces);
    return out_n;
}

int olm_vocab_encode_spm(const struct olm_vocab *vocab, const char *text,
                          int32_t *output, int max_tokens) {
    if (!vocab || !text || !output || max_tokens <= 0) return -1;

    int text_len = (int)strlen(text);
    int pos = 0;
    int n_out = 0;

    while (pos < text_len && n_out < max_tokens) {
        int best_len = 0;
        int best_id = -1;

        for (int i = 0; i < vocab->n_tokens; i++) {
            const char *tt = vocab->tokens[i].text;
            int tlen = (int)strlen(tt);
            if (tlen > best_len && tlen <= text_len - pos) {
                if (memmem(text + pos, (size_t)(text_len - pos),
                           tt, (size_t)tlen) == text + pos) {
                    best_len = tlen;
                    best_id = i;
                }
            }
        }

        if (best_id >= 0) {
            output[n_out++] = best_id;
            pos += best_len;
        } else {
            char raw[2] = { text[pos], '\0' };
            int bid = olm_vocab_find_token(vocab, raw);
            if (bid < 0) {
                char byte_buf[10];
                snprintf(byte_buf, sizeof(byte_buf), "<0x%02X>", (uint8_t)text[pos]);
                bid = olm_vocab_find_token(vocab, byte_buf);
            }
            if (bid >= 0) {
                output[n_out++] = bid;
            }
            pos++;
        }
    }

    return n_out;
}

int olm_vocab_encode(const struct olm_vocab *vocab, const char *text,
                      int32_t *output, int max_tokens) {
    if (!vocab || !text || !output || max_tokens <= 0) return -1;

    switch (vocab->type) {
        case OLM_VOCAB_BPE:
            return olm_vocab_encode_bpe(vocab, text, output, max_tokens);
        case OLM_VOCAB_SPM:
        case OLM_VOCAB_UGM:
            return olm_vocab_encode_spm(vocab, text, output, max_tokens);
        default:
            return olm_vocab_encode_spm(vocab, text, output, max_tokens);
    }
}

static int utf8_cp_bytes(uint32_t cp, uint8_t *out) {
    if (cp < 0x80) {
        out[0] = (uint8_t)cp;
        return 1;
    }
    if (cp < 0x800) {
        out[0] = (uint8_t)(0xC0 | (cp >> 6));
        out[1] = (uint8_t)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (uint8_t)(0xE0 | (cp >> 12));
        out[1] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (uint8_t)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (uint8_t)(0xF0 | (cp >> 18));
    out[1] = (uint8_t)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (uint8_t)(0x80 | (cp & 0x3F));
    return 4;
}

int olm_vocab_decode(const struct olm_vocab *vocab, const int32_t *tokens,
                      int n_tokens, char *text, int max_len) {
    if (!vocab || !tokens || !text || max_len <= 0) return -1;
    if (n_tokens <= 0) { text[0] = '\0'; return 0; }

    int buf_cap = 4096;
    uint8_t *bytes = malloc((size_t)buf_cap);
    if (!bytes) return -1;
    int n_bytes = 0;

    for (int i = 0; i < n_tokens; i++) {
        int id = (int)tokens[i];
        if (id < 0 || id >= vocab->n_tokens) continue;
        const char *tt = vocab->tokens[id].text;

        int bv = byte_token_value(tt);
        if (bv >= 0) {
            if (n_bytes >= buf_cap) {
                buf_cap *= 2;
                uint8_t *tmp = realloc(bytes, (size_t)buf_cap);
                if (!tmp) { free(bytes); return -1; }
                bytes = tmp;
            }
            bytes[n_bytes++] = (uint8_t)bv;
        } else {
            int tlen = (int)strlen(tt);
            int in_pos = 0;
            while (in_pos < tlen) {
                if (n_bytes + 4 >= buf_cap) {
                    buf_cap *= 2;
                    uint8_t *tmp = realloc(bytes, (size_t)buf_cap);
                    if (!tmp) { free(bytes); return -1; }
                    bytes = tmp;
                }
                uint32_t cp;
                int seq_len;
                uint8_t b0 = (uint8_t)tt[in_pos];
                if (b0 < 0x80) {
                    cp = b0; seq_len = 1;
                } else if ((b0 & 0xE0) == 0xC0 && in_pos + 1 < tlen) {
                    cp = b0 & 0x1F; cp = (cp << 6) | ((uint8_t)tt[in_pos+1] & 0x3F);
                    seq_len = (cp >= 0x80) ? 2 : -1;
                } else if ((b0 & 0xF0) == 0xE0 && in_pos + 2 < tlen) {
                    cp = b0 & 0x0F; cp = (cp << 6) | ((uint8_t)tt[in_pos+1] & 0x3F);
                    cp = (cp << 6) | ((uint8_t)tt[in_pos+2] & 0x3F);
                    seq_len = (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) ? 3 : -1;
                } else if ((b0 & 0xF8) == 0xF0 && in_pos + 3 < tlen) {
                    cp = b0 & 0x07; cp = (cp << 6) | ((uint8_t)tt[in_pos+1] & 0x3F);
                    cp = (cp << 6) | ((uint8_t)tt[in_pos+2] & 0x3F);
                    cp = (cp << 6) | ((uint8_t)tt[in_pos+3] & 0x3F);
                    seq_len = (cp >= 0x10000 && cp <= 0x10FFFF) ? 4 : -1;
                } else {
                    seq_len = -1;
                }
                if (seq_len < 0) {
                    bytes[n_bytes++] = (uint8_t)tt[in_pos];
                    in_pos++;
                } else {
                    int byte_val = gpt2_unicode_to_byte(cp);
                    if (byte_val >= 0) {
                        bytes[n_bytes++] = (uint8_t)byte_val;
                    } else {
                        for (int k = 0; k < seq_len; k++) {
                            bytes[n_bytes++] = (uint8_t)tt[in_pos + k];
                        }
                    }
                    in_pos += seq_len;
                }
            }
        }
    }

    int out_pos = 0;
    int in_pos = 0;
    while (in_pos < n_bytes && out_pos < max_len - 1) {
        uint32_t cp;
        int seq_len;

        uint8_t b0 = bytes[in_pos];
        if (b0 < 0x80) {
            cp = b0;
            seq_len = 1;
        } else if ((b0 & 0xE0) == 0xC0 && in_pos + 1 < n_bytes) {
            cp = b0 & 0x1F;
            cp = (cp << 6) | (bytes[in_pos + 1] & 0x3F);
            seq_len = (cp >= 0x80) ? 2 : -1;
        } else if ((b0 & 0xF0) == 0xE0 && in_pos + 2 < n_bytes) {
            cp = b0 & 0x0F;
            cp = (cp << 6) | (bytes[in_pos + 1] & 0x3F);
            cp = (cp << 6) | (bytes[in_pos + 2] & 0x3F);
            seq_len = (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) ? 3 : -1;
        } else if ((b0 & 0xF8) == 0xF0 && in_pos + 3 < n_bytes) {
            cp = b0 & 0x07;
            cp = (cp << 6) | (bytes[in_pos + 1] & 0x3F);
            cp = (cp << 6) | (bytes[in_pos + 2] & 0x3F);
            cp = (cp << 6) | (bytes[in_pos + 3] & 0x3F);
            seq_len = (cp >= 0x10000 && cp <= 0x10FFFF) ? 4 : -1;
        } else {
            seq_len = -1;
        }

        if (seq_len < 0) {
            cp = UTF8_REPLACEMENT;
            in_pos++;
        } else {
            in_pos += seq_len;
        }

        uint8_t enc[4];
        int enc_len = utf8_cp_bytes(cp, enc);
        if (out_pos + enc_len >= max_len - 1) {
            enc_len = max_len - 1 - out_pos;
            if (enc_len > 0) memcpy(text + out_pos, enc, (size_t)enc_len);
            out_pos += enc_len;
            break;
        }
        memcpy(text + out_pos, enc, (size_t)enc_len);
        out_pos += enc_len;
    }

    text[out_pos] = '\0';
    free(bytes);
    return out_pos;
}

bool olm_vocab_is_eog(const struct olm_vocab *vocab, int token) {
    if (!vocab) return false;
    return token == vocab->token_eos;
}

struct olm_vocab *olm_vocab_load_from_model_file(const char *path) {
    if (!path) return NULL;

    struct olm_init_params params = { .no_alloc = true };
    struct olm_context *ctx = olm_init_from_file(path, params);
    if (!ctx) return NULL;

    struct olm_vocab *vocab = olm_vocab_init();
    if (!vocab) { olm_free(ctx); return NULL; }

    // Determine vocab type
    int64_t model_kid = olm_find_key(ctx, "tokenizer.ggml.model");
    if (model_kid >= 0 && olm_get_kv_type(ctx, model_kid) == OLM_KV_STRING) {
        const char *model_type = olm_get_val_str(ctx, model_kid);
        if (strcmp(model_type, "gpt2") == 0) {
            vocab->type = OLM_VOCAB_BPE;
        } else if (strcmp(model_type, "llama") == 0) {
            vocab->type = OLM_VOCAB_SPM;
        } else if (strcmp(model_type, "wordpiece") == 0) {
            vocab->type = OLM_VOCAB_WPM;
        } else if (strcmp(model_type, "unigram") == 0) {
            vocab->type = OLM_VOCAB_UGM;
        } else {
            vocab->type = OLM_VOCAB_SPM;
        }
    } else {
        vocab->type = OLM_VOCAB_SPM;
    }

    // Load tokens
    int64_t tokens_kid = olm_find_key(ctx, "tokenizer.ggml.tokens");
    if (tokens_kid >= 0 && olm_get_kv_type(ctx, tokens_kid) == OLM_KV_ARRAY) {
        int64_t n_tok = (int64_t)olm_get_arr_n(ctx, tokens_kid);
        for (int64_t i = 0; i < n_tok; i++) {
            const char *token_str = olm_get_arr_str(ctx, tokens_kid, (size_t)i);
            if (token_str) {
                olm_vocab_add_token(vocab, token_str, 0.0f);
            }
        }
    }

    // Load scores
    int64_t scores_kid = olm_find_key(ctx, "tokenizer.ggml.scores");
    if (scores_kid >= 0 && olm_get_kv_type(ctx, scores_kid) == OLM_KV_ARRAY) {
        size_t n_scores = olm_get_arr_n(ctx, scores_kid);
        const float *scores = (const float *)olm_get_arr_data(ctx, scores_kid);
        int max_tok = vocab->n_tokens < (int)n_scores ? vocab->n_tokens : (int)n_scores;
        for (int i = 0; i < max_tok; i++) {
            vocab->tokens[i].score = scores[i];
        }
    }

    // Load BPE merges
    int64_t merges_kid = olm_find_key(ctx, "tokenizer.ggml.merges");
    if (merges_kid >= 0 && olm_get_kv_type(ctx, merges_kid) == OLM_KV_ARRAY) {
        size_t n_merges = olm_get_arr_n(ctx, merges_kid);
        for (size_t i = 0; i < n_merges; i++) {
            const char *merge_str = olm_get_arr_str(ctx, merges_kid, i);
            if (!merge_str) continue;
            // Format: "token1 token2"
            const char *space = strchr(merge_str, ' ');
            if (!space) continue;
            size_t a_len = (size_t)(space - merge_str);
            if (a_len == 0 || a_len >= OLM_VOCAB_MAX_TOKEN_SIZE) continue;
            char a_buf[OLM_VOCAB_MAX_TOKEN_SIZE];
            memcpy(a_buf, merge_str, a_len);
            a_buf[a_len] = '\0';
            const char *b_str = space + 1;
            int a_id = olm_vocab_find_token(vocab, a_buf);
            int b_id = olm_vocab_find_token(vocab, b_str);
            if (a_id >= 0 && b_id >= 0) {
                olm_vocab_add_bpe_rank(vocab, (uint32_t)a_id, (uint32_t)b_id, (int)i);
            }
        }
    }

    // Load special token IDs - try multiple naming conventions
    const char *bos_keys[] = {"tokenizer.ggml.bos_token_id", "tokenizer.ggml.bos_id", NULL};
    for (int ki = 0; bos_keys[ki]; ki++) {
        int64_t kid = olm_find_key(ctx, bos_keys[ki]);
        if (kid >= 0) {
            int64_t id;
            if (olm_get_kv_type(ctx, kid) == OLM_KV_UINT32)
                id = (int64_t)olm_get_val_u32(ctx, kid);
            else if (olm_get_kv_type(ctx, kid) == OLM_KV_INT32)
                id = (int64_t)olm_get_val_i32(ctx, kid);
            else break;
            olm_vocab_set_special(vocab, (int32_t)id, 0);
            break;
        }
    }
    const char *eos_keys[] = {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eos_id", NULL};
    for (int ki = 0; eos_keys[ki]; ki++) {
        int64_t kid = olm_find_key(ctx, eos_keys[ki]);
        if (kid >= 0) {
            int64_t id;
            if (olm_get_kv_type(ctx, kid) == OLM_KV_UINT32)
                id = (int64_t)olm_get_val_u32(ctx, kid);
            else if (olm_get_kv_type(ctx, kid) == OLM_KV_INT32)
                id = (int64_t)olm_get_val_i32(ctx, kid);
            else break;
            olm_vocab_set_special(vocab, (int32_t)id, 1);
            break;
        }
    }
    const char *pad_keys[] = {"tokenizer.ggml.padding_token_id", "tokenizer.ggml.padding_id", NULL};
    for (int ki = 0; pad_keys[ki]; ki++) {
        int64_t kid = olm_find_key(ctx, pad_keys[ki]);
        if (kid >= 0) {
            int64_t id = (int64_t)olm_get_val_u32(ctx, kid);
            olm_vocab_set_special(vocab, (int32_t)id, 5);
            break;
        }
    }

    olm_free(ctx);
    return vocab;
}
