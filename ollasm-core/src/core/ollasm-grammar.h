#ifndef OLLASM_GRAMMAR_H
#define OLLASM_GRAMMAR_H

#include "ollasm-types.h"
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#define OLM_GRAMMAR_MAX_RULES 256
#define OLM_GRAMMAR_MAX_STACK 64
#define OLM_GRAMMAR_MAX_SYMBOLS 4096
#define OLM_GRAMMAR_MAX_STATES 4096
#define OLM_GRAMMAR_MAX_TRANSITIONS 16384

enum olm_grammar_symbol_type {
    OLM_GRAMMAR_RULE_REF,
    OLM_GRAMMAR_CHAR,
    OLM_GRAMMAR_CHAR_RANGE,
    OLM_GRAMMAR_CHAR_NOT,
    OLM_GRAMMAR_CHAR_ALT,
};

struct olm_grammar_symbol {
    enum olm_grammar_symbol_type type;
    union {
        uint32_t rule_id;
        uint32_t char_code;
        struct { uint32_t lo; uint32_t hi; } char_range;
    };
};

struct olm_grammar_element {
    uint32_t symbol_id;
    uint32_t next;
    uint32_t prev;
};

struct olm_grammar_rule {
    uint32_t *elements;
    int n_elements;
    int capacity;
};

struct olm_grammar_rule_ref {
    uint32_t rule_id;
    uint32_t alternative_id;
};

struct olm_grammar_state {
    uint32_t rule_stack[OLM_GRAMMAR_MAX_STACK];
    int      stack_depth;
    uint32_t element_pos;
};

struct olm_grammar_transition {
    uint32_t from_state;
    uint32_t to_state;
    uint32_t char_min;
    uint32_t char_max;
};

struct olm_grammar {
    struct olm_grammar_rule *rules;
    int n_rules;
    int capacity;

    struct olm_grammar_element *elements;
    int n_elements;

    struct olm_grammar_symbol *symbols;
    int n_symbols;

    struct olm_grammar_state *states;
    int n_states;
    int states_capacity;

    struct olm_grammar_transition *transitions;
    int n_transitions;

    uint32_t start_rule_id;

    uint32_t char_codes[256];
    int n_char_codes;
};

struct olm_grammar *olm_grammar_init(void);
void olm_grammar_free(struct olm_grammar *g);

int  olm_grammar_add_rule(struct olm_grammar *g);
int  olm_grammar_add_symbol_char(struct olm_grammar *g, uint32_t c);
int  olm_grammar_add_symbol_rule(struct olm_grammar *g, uint32_t rule_id);
int  olm_grammar_add_symbol_alt(struct olm_grammar *g, uint32_t a, uint32_t b);
int  olm_grammar_add_element(struct olm_grammar *g, uint32_t rule_id, uint32_t symbol_id);

bool olm_grammar_parse_ebnf(struct olm_grammar *g, const char *source);

bool olm_grammar_compile(struct olm_grammar *g);
bool olm_grammar_accepts_token(const struct olm_grammar *g, uint32_t state_id, int32_t token, const int32_t *vocab_ids, int n_vocab, const char *vocab_text);
uint32_t olm_grammar_next_state(const struct olm_grammar *g, uint32_t state_id, uint32_t char_code);

#endif
