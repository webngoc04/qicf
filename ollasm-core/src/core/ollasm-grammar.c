#include "ollasm-grammar.h"
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <stdio.h>

#define OLM_INIT_RULES 16
#define OLM_EPSILON 0xFFFFFFFFU
#define OLM_MAX_NAMES 256

static int is_id_start(int c) { return isalpha(c) || c == '_'; }
static int is_id_cont(int c)  { return isalnum(c) || c == '_'; }

struct olm_grammar *olm_grammar_init(void) {
    struct olm_grammar *g = calloc(1, sizeof(*g));
    if (!g) return NULL;
    g->capacity = OLM_INIT_RULES;
    g->rules = calloc(g->capacity, sizeof(struct olm_grammar_rule));
    g->symbols = calloc(OLM_GRAMMAR_MAX_SYMBOLS, sizeof(struct olm_grammar_symbol));
    g->elements = calloc(OLM_GRAMMAR_MAX_SYMBOLS, sizeof(struct olm_grammar_element));
    g->states_capacity = OLM_GRAMMAR_MAX_STATES;
    g->states = calloc(g->states_capacity, sizeof(struct olm_grammar_state));
    g->transitions = calloc(OLM_GRAMMAR_MAX_TRANSITIONS, sizeof(struct olm_grammar_transition));
    if (!g->rules || !g->symbols || !g->elements || !g->states || !g->transitions) {
        free(g->rules); free(g->symbols); free(g->elements);
        free(g->states); free(g->transitions); free(g);
        return NULL;
    }
    return g;
}

void olm_grammar_free(struct olm_grammar *g) {
    if (!g) return;
    for (int i = 0; i < g->n_rules; i++) {
        free(g->rules[i].elements);
    }
    free(g->rules);
    free(g->symbols);
    free(g->elements);
    free(g->states);
    free(g->transitions);
    free(g);
}

int olm_grammar_add_rule(struct olm_grammar *g) {
    if (g->n_rules >= OLM_GRAMMAR_MAX_RULES) return -1;
    if (g->n_rules >= g->capacity) {
        int nc = g->capacity ? g->capacity * 2 : OLM_INIT_RULES;
        if (nc > OLM_GRAMMAR_MAX_RULES) nc = OLM_GRAMMAR_MAX_RULES;
        struct olm_grammar_rule *nr = realloc(g->rules, nc * sizeof(struct olm_grammar_rule));
        if (!nr) return -1;
        memset(nr + g->capacity, 0, (nc - g->capacity) * sizeof(struct olm_grammar_rule));
        g->rules = nr;
        g->capacity = nc;
    }
    int id = g->n_rules++;
    g->rules[id].elements = NULL;
    g->rules[id].n_elements = 0;
    g->rules[id].capacity = 0;
    return id;
}

int olm_grammar_add_symbol_char(struct olm_grammar *g, uint32_t c) {
    if (g->n_symbols >= OLM_GRAMMAR_MAX_SYMBOLS) return -1;
    int id = g->n_symbols++;
    g->symbols[id].type = OLM_GRAMMAR_CHAR;
    g->symbols[id].char_code = c;
    return id;
}

int olm_grammar_add_symbol_rule(struct olm_grammar *g, uint32_t rule_id) {
    if (g->n_symbols >= OLM_GRAMMAR_MAX_SYMBOLS) return -1;
    int id = g->n_symbols++;
    g->symbols[id].type = OLM_GRAMMAR_RULE_REF;
    g->symbols[id].rule_id = rule_id;
    return id;
}

int olm_grammar_add_symbol_alt(struct olm_grammar *g, uint32_t a, uint32_t b) {
    if (g->n_symbols >= OLM_GRAMMAR_MAX_SYMBOLS) return -1;
    int id = g->n_symbols++;
    g->symbols[id].type = OLM_GRAMMAR_CHAR_ALT;
    g->symbols[id].rule_id = a;
    g->symbols[id].char_code = b;
    return id;
}

int olm_grammar_add_element(struct olm_grammar *g, uint32_t rule_id, uint32_t symbol_id) {
    if (rule_id >= (uint32_t)g->n_rules) return -1;
    struct olm_grammar_rule *r = &g->rules[rule_id];
    if (r->n_elements >= r->capacity) {
        int nc = r->capacity ? r->capacity * 2 : 4;
        if (nc > OLM_GRAMMAR_MAX_SYMBOLS) nc = OLM_GRAMMAR_MAX_SYMBOLS;
        uint32_t *ne = realloc(r->elements, nc * sizeof(uint32_t));
        if (!ne) return -1;
        r->elements = ne;
        r->capacity = nc;
    }
    int id = r->n_elements++;
    r->elements[id] = symbol_id;
    if (g->n_elements < OLM_GRAMMAR_MAX_SYMBOLS) {
        int eid = g->n_elements++;
        g->elements[eid].symbol_id = symbol_id;
        g->elements[eid].next = id + 1 < r->n_elements ? id + 1 : 0;
        g->elements[eid].prev = id > 0 ? id - 1 : 0;
    }
    return id;
}

struct name_entry {
    char name[128];
    int rid;
};

struct pctx {
    const char *p;
    struct olm_grammar *g;
    struct name_entry names[OLM_MAX_NAMES];
    int n_names;
};

static void pskip(struct pctx *c) {
    while (isspace((unsigned char)*c->p)) c->p++;
}

static int ppeek(struct pctx *c) {
    pskip(c);
    return (unsigned char)*c->p;
}

static int parse_ident(struct pctx *c, char *buf, int max) {
    pskip(c);
    if (!is_id_start((unsigned char)*c->p)) return 0;
    int i = 0;
    while (i < max - 1 && is_id_cont((unsigned char)*c->p)) {
        buf[i++] = *c->p++;
    }
    buf[i] = 0;
    return i;
}

static int find_or_add_rule(struct pctx *c, const char *name) {
    for (int i = 0; i < c->n_names; i++) {
        if (strcmp(c->names[i].name, name) == 0) {
            return c->names[i].rid;
        }
    }
    if (c->n_names >= OLM_MAX_NAMES) return -1;
    int rid = olm_grammar_add_rule(c->g);
    if (rid < 0) return -1;
    int ni = c->n_names++;
    int nl = strlen(name);
    if (nl > 127) nl = 127;
    memcpy(c->names[ni].name, name, nl);
    c->names[ni].name[nl] = 0;
    c->names[ni].rid = rid;
    return rid;
}

static uint32_t parse_expr(struct pctx *c);

static uint32_t parse_primary(struct pctx *c) {
    pskip(c);
    if (*c->p == '\'') {
        c->p++;
        int ch = (unsigned char)*c->p;
        if (ch == '\\') {
            c->p++;
            switch (*c->p) {
                case 'n': ch = '\n'; break;
                case 't': ch = '\t'; break;
                case 'r': ch = '\r'; break;
                case '\\': ch = '\\'; break;
                case '\'': ch = '\''; break;
                case '"': ch = '"'; break;
                case '0': ch = '\0'; break;
                default: ch = (unsigned char)*c->p; break;
            }
            if (*c->p) c->p++;
        } else {
            if (*c->p) c->p++;
        }
        if (*c->p != '\'') return OLM_EPSILON;
        c->p++;
        return olm_grammar_add_symbol_char(c->g, (uint32_t)ch);
    }
    if (*c->p == '"') {
        c->p++;
        int rid = olm_grammar_add_rule(c->g);
        while (*c->p && *c->p != '"') {
            int ch = (unsigned char)*c->p;
            if (ch == '\\') {
                c->p++;
                switch (*c->p) {
                    case 'n': ch = '\n'; break;
                    case 't': ch = '\t'; break;
                    case 'r': ch = '\r'; break;
                    case '\\': ch = '\\'; break;
                    case '\'': ch = '\''; break;
                    case '"': ch = '"'; break;
                    default: ch = (unsigned char)*c->p; break;
                }
            }
            if (*c->p) c->p++;
            uint32_t sym = olm_grammar_add_symbol_char(c->g, (uint32_t)ch);
            olm_grammar_add_element(c->g, (uint32_t)rid, sym);
        }
        if (*c->p == '"') c->p++;
        return olm_grammar_add_symbol_rule(c->g, (uint32_t)rid);
    }
    if (*c->p == '[') {
        c->p++;
        int neg = 0;
        if (*c->p == '^') { neg = 1; c->p++; }
        uint32_t result = OLM_EPSILON;
        while (*c->p && *c->p != ']') {
            int a = (unsigned char)*c->p; c->p++;
            int b = a;
            if (*c->p == '-' && *(c->p + 1) && *(c->p + 1) != ']') {
                c->p++;
                b = (unsigned char)*c->p; c->p++;
            }
            uint32_t s;
            if (a == b) {
                s = olm_grammar_add_symbol_char(c->g, (uint32_t)a);
            } else {
                s = c->g->n_symbols++;
                c->g->symbols[s].type = OLM_GRAMMAR_CHAR_RANGE;
                c->g->symbols[s].char_range.lo = (uint32_t)a;
                c->g->symbols[s].char_range.hi = (uint32_t)b;
            }
            if (result == OLM_EPSILON) {
                result = s;
            } else {
                result = olm_grammar_add_symbol_alt(c->g, result, s);
            }
        }
        if (*c->p == ']') c->p++;
        if (neg) {
            if (result == OLM_EPSILON) {
                int sid = c->g->n_symbols++;
                c->g->symbols[sid].type = OLM_GRAMMAR_CHAR_NOT;
                c->g->symbols[sid].char_range.lo = 0;
                c->g->symbols[sid].char_range.hi = 0x10FFFF;
                result = sid;
            } else {
                int sid = c->g->n_symbols++;
                c->g->symbols[sid].type = OLM_GRAMMAR_CHAR_NOT;
                c->g->symbols[sid].rule_id = result;
                result = sid;
            }
        }
        return result;
    }
    if (*c->p == '(') {
        c->p++;
        uint32_t e = parse_expr(c);
        pskip(c);
        if (*c->p == ')') c->p++;
        return e;
    }
    if (is_id_start((unsigned char)*c->p)) {
        char name[128];
        int nn = parse_ident(c, name, 128);
        if (nn == 0) return OLM_EPSILON;
        int rid = find_or_add_rule(c, name);
        if (rid < 0) return OLM_EPSILON;
        return olm_grammar_add_symbol_rule(c->g, (uint32_t)rid);
    }
    return OLM_EPSILON;
}

static uint32_t parse_suffix(struct pctx *c) {
    uint32_t p = parse_primary(c);
    if (p == OLM_EPSILON) return OLM_EPSILON;
    pskip(c);
    if (*c->p == '?') {
        c->p++;
        return olm_grammar_add_symbol_alt(c->g, p, OLM_EPSILON);
    }
    if (*c->p == '*') {
        c->p++;
        int rid = olm_grammar_add_rule(c->g);
        uint32_t ref = olm_grammar_add_symbol_rule(c->g, (uint32_t)rid);
        olm_grammar_add_element(c->g, (uint32_t)rid, p);
        olm_grammar_add_element(c->g, (uint32_t)rid, ref);
        return olm_grammar_add_symbol_alt(c->g, ref, OLM_EPSILON);
    }
    if (*c->p == '+') {
        c->p++;
        int rid = olm_grammar_add_rule(c->g);
        uint32_t ref = olm_grammar_add_symbol_rule(c->g, (uint32_t)rid);
        olm_grammar_add_element(c->g, (uint32_t)rid, p);
        olm_grammar_add_element(c->g, (uint32_t)rid, ref);
        int rid2 = olm_grammar_add_rule(c->g);
        olm_grammar_add_element(c->g, (uint32_t)rid2, p);
        uint32_t ref2 = olm_grammar_add_symbol_rule(c->g, (uint32_t)rid);
        olm_grammar_add_element(c->g, (uint32_t)rid2, ref2);
        return olm_grammar_add_symbol_alt(c->g,
            olm_grammar_add_symbol_rule(c->g, (uint32_t)rid2),
            OLM_EPSILON);
    }
    return p;
}

static void parse_seq(struct pctx *c, uint32_t rid) {
    while (1) {
        pskip(c);
        if (!*c->p || *c->p == '|' || *c->p == ')' || *c->p == '\n') break;
        uint32_t s = parse_suffix(c);
        if (s == OLM_EPSILON) break;
        olm_grammar_add_element(c->g, rid, s);
    }
}

static uint32_t collapse_seq(struct pctx *c, uint32_t rid) {
    struct olm_grammar_rule *r = &c->g->rules[rid];
    if (r->n_elements == 0) {
        r->n_elements = 0;
        return OLM_EPSILON;
    }
    if (r->n_elements == 1) {
        uint32_t sym = r->elements[0];
        r->n_elements = 0;
        return sym;
    }
    return olm_grammar_add_symbol_rule(c->g, rid);
}

static uint32_t parse_expr(struct pctx *c) {
    int rid = olm_grammar_add_rule(c->g);
    parse_seq(c, (uint32_t)rid);
    uint32_t sym = collapse_seq(c, (uint32_t)rid);

    while (ppeek(c) == '|') {
        c->p++;
        int rid2 = olm_grammar_add_rule(c->g);
        parse_seq(c, (uint32_t)rid2);
        uint32_t rhs = collapse_seq(c, (uint32_t)rid2);

        if (sym == OLM_EPSILON && rhs == OLM_EPSILON) {
            sym = OLM_EPSILON;
        } else if (sym == OLM_EPSILON) {
            sym = olm_grammar_add_symbol_alt(c->g, rhs, OLM_EPSILON);
        } else if (rhs == OLM_EPSILON) {
            sym = olm_grammar_add_symbol_alt(c->g, sym, OLM_EPSILON);
        } else {
            sym = olm_grammar_add_symbol_alt(c->g, sym, rhs);
        }
    }
    return sym;
}

bool olm_grammar_parse_ebnf(struct olm_grammar *g, const char *source) {
    struct pctx c;
    c.p = source;
    c.g = g;
    c.n_names = 0;

    while (1) {
        pskip(&c);
        if (!*c.p) break;
        if (*c.p == '#') {
            while (*c.p && *c.p != '\n') c.p++;
            continue;
        }
        if (*c.p == '\n') { c.p++; continue; }

        char name[128];
        int nn = parse_ident(&c, name, 128);
        if (nn == 0) return false;

        pskip(&c);
        if (*c.p != ':' || *(c.p+1) != ':') return false;
        c.p += 2;
        if (*c.p == '=') c.p++;

        int rid = find_or_add_rule(&c, name);
        if (rid < 0) return false;
        g->start_rule_id = (uint32_t)rid;

        uint32_t sym = parse_expr(&c);
        if (sym != OLM_EPSILON) {
            olm_grammar_add_element(g, (uint32_t)rid, sym);
        }
        pskip(&c);
        if (*c.p == '\n') c.p++;
        else if (*c.p) {
            while (*c.p && *c.p != '\n') c.p++;
        }
    }
    return g->n_rules > 0;
}

struct gstack {
    uint32_t rules[OLM_GRAMMAR_MAX_STACK];
    uint32_t poses[OLM_GRAMMAR_MAX_STACK];
    int depth;
};

static void gs_push(struct gstack *s, uint32_t rid, uint32_t pos) {
    if (s->depth < OLM_GRAMMAR_MAX_STACK) {
        s->rules[s->depth] = rid;
        s->poses[s->depth] = pos;
        s->depth++;
    }
}

static void gs_pop(struct gstack *s) {
    if (s->depth > 0) s->depth--;
}

static uint32_t gs_top_rule(const struct gstack *s) {
    return s->depth > 0 ? s->rules[s->depth - 1] : OLM_EPSILON;
}

static uint32_t gs_top_pos(const struct gstack *s) {
    return s->depth > 0 ? s->poses[s->depth - 1] : 0;
}

static uint32_t gs_hash(const struct gstack *s) {
    uint32_t h = 5381;
    h = ((h << 5) + h) ^ (uint32_t)s->depth;
    for (int i = 0; i < s->depth; i++) {
        h = ((h << 5) + h) ^ s->rules[i];
        h = ((h << 5) + h) ^ s->poses[i];
    }
    return h;
}

static void gs_advance_top(struct gstack *s) {
    if (s->depth > 0) s->poses[s->depth - 1]++;
}

struct trans_result {
    uint32_t lo;
    uint32_t hi;
    struct gstack stack;
};

#define MAX_WORK 4096
#define MAX_TRAN 512
#define MAX_VIS 4096

static void resolve_branch(struct olm_grammar *g, struct gstack st, uint32_t sid,
                           struct trans_result *res, int *nr,
                           struct gstack *wl, int *nw, uint32_t *wh, int *nwh);

static void resolve_sym(struct olm_grammar *g, struct gstack st, uint32_t sid,
                        struct trans_result *res, int *nr,
                        struct gstack *wl, int *nw, uint32_t *wh, int *nwh) {
    if (sid >= (uint32_t)g->n_symbols) return;
    struct olm_grammar_symbol *sym = &g->symbols[sid];
    switch (sym->type) {
        case OLM_GRAMMAR_CHAR:
            if (*nr < MAX_TRAN) {
                res[*nr].lo = sym->char_code;
                res[*nr].hi = sym->char_code;
                gs_advance_top(&st);
                res[*nr].stack = st;
                (*nr)++;
            }
            break;
        case OLM_GRAMMAR_CHAR_RANGE:
            if (*nr < MAX_TRAN) {
                res[*nr].lo = sym->char_range.lo;
                res[*nr].hi = sym->char_range.hi;
                gs_advance_top(&st);
                res[*nr].stack = st;
                (*nr)++;
            }
            break;
        case OLM_GRAMMAR_CHAR_NOT: {
            uint32_t rlo = 0, rhi = 0x10FFFF;
            uint32_t t = sym->rule_id;
            if (t != OLM_EPSILON && t < (uint32_t)g->n_symbols) {
                if (g->symbols[t].type == OLM_GRAMMAR_CHAR_RANGE) {
                    rlo = g->symbols[t].char_range.lo;
                    rhi = g->symbols[t].char_range.hi;
                } else if (g->symbols[t].type == OLM_GRAMMAR_CHAR) {
                    rlo = rhi = g->symbols[t].char_code;
                }
            }
            struct gstack sa = st;
            gs_advance_top(&sa);
            if (rlo > 0 && *nr < MAX_TRAN) {
                res[*nr].lo = 0;
                res[*nr].hi = rlo - 1;
                res[*nr].stack = sa;
                (*nr)++;
            }
            if (rhi < 0x10FFFF && *nr < MAX_TRAN) {
                res[*nr].lo = rhi + 1;
                res[*nr].hi = 0x10FFFF;
                res[*nr].stack = sa;
                (*nr)++;
            }
            break;
        }
        case OLM_GRAMMAR_RULE_REF: {
            gs_advance_top(&st);
            gs_push(&st, sym->rule_id, 0);
            uint32_t h = gs_hash(&st);
            int dup = 0;
            for (int vi = 0; vi < *nwh; vi++) {
                if (wh[vi] == h) { dup = 1; break; }
            }
            if (!dup && *nw < MAX_WORK) {
                if (*nwh < MAX_VIS) wh[(*nwh)++] = h;
                wl[*nw] = st;
                (*nw)++;
            }
            break;
        }
        case OLM_GRAMMAR_CHAR_ALT:
            resolve_branch(g, st, sym->rule_id, res, nr, wl, nw, wh, nwh);
            resolve_branch(g, st, sym->char_code, res, nr, wl, nw, wh, nwh);
            break;
    }
}

static void resolve_branch(struct olm_grammar *g, struct gstack st, uint32_t sid,
                           struct trans_result *res, int *nr,
                           struct gstack *wl, int *nw, uint32_t *wh, int *nwh) {
    if (sid == OLM_EPSILON) {
        uint32_t h = gs_hash(&st);
        int dup = 0;
        for (int vi = 0; vi < *nwh; vi++) {
            if (wh[vi] == h) { dup = 1; break; }
        }
        if (!dup && *nw < MAX_WORK) {
            if (*nwh < MAX_VIS) wh[(*nwh)++] = h;
            wl[*nw] = st;
            (*nw)++;
        }
        return;
    }
    if (sid >= (uint32_t)g->n_symbols) return;
    struct olm_grammar_symbol *sym = &g->symbols[sid];
    if (sym->type == OLM_GRAMMAR_RULE_REF) {
        gs_advance_top(&st);
        gs_push(&st, sym->rule_id, 0);
        uint32_t h = gs_hash(&st);
        int dup = 0;
        for (int vi = 0; vi < *nwh; vi++) {
            if (wh[vi] == h) { dup = 1; break; }
        }
        if (!dup && *nw < MAX_WORK) {
            if (*nwh < MAX_VIS) wh[(*nwh)++] = h;
            wl[*nw] = st;
            (*nw)++;
        }
    } else {
        resolve_sym(g, st, sid, res, nr, wl, nw, wh, nwh);
    }
}

static void process_state(struct olm_grammar *g, struct gstack st,
                          struct trans_result *res, int *nr,
                          struct gstack *wl, int *nw, uint32_t *wh, int *nwh) {
    uint32_t rid = gs_top_rule(&st);
    if (rid == OLM_EPSILON) return;
    uint32_t pos = gs_top_pos(&st);
    struct olm_grammar_rule *r = &g->rules[rid];

    if (pos >= (uint32_t)r->n_elements) {
        if (st.depth > 1) {
            gs_pop(&st);
            gs_advance_top(&st);
            uint32_t h = gs_hash(&st);
            int dup = 0;
            for (int vi = 0; vi < *nwh; vi++) {
                if (wh[vi] == h) { dup = 1; break; }
            }
            if (!dup && *nw < MAX_WORK) {
                if (*nwh < MAX_VIS) wh[(*nwh)++] = h;
                wl[*nw] = st;
                (*nw)++;
            }
        }
        return;
    }

    uint32_t sym_id = r->elements[pos];
    if (sym_id >= (uint32_t)g->n_symbols) return;
    struct olm_grammar_symbol *sym = &g->symbols[sym_id];

    switch (sym->type) {
        case OLM_GRAMMAR_CHAR:
            if (*nr < MAX_TRAN) {
                res[*nr].lo = sym->char_code;
                res[*nr].hi = sym->char_code;
                struct gstack sa = st;
                gs_advance_top(&sa);
                res[*nr].stack = sa;
                (*nr)++;
            }
            break;
        case OLM_GRAMMAR_CHAR_RANGE:
            if (*nr < MAX_TRAN) {
                res[*nr].lo = sym->char_range.lo;
                res[*nr].hi = sym->char_range.hi;
                struct gstack sa = st;
                gs_advance_top(&sa);
                res[*nr].stack = sa;
                (*nr)++;
            }
            break;
        case OLM_GRAMMAR_CHAR_NOT: {
            uint32_t rlo = 0, rhi = 0x10FFFF;
            uint32_t t = sym->rule_id;
            if (t != OLM_EPSILON && t < (uint32_t)g->n_symbols) {
                if (g->symbols[t].type == OLM_GRAMMAR_CHAR_RANGE) {
                    rlo = g->symbols[t].char_range.lo;
                    rhi = g->symbols[t].char_range.hi;
                } else if (g->symbols[t].type == OLM_GRAMMAR_CHAR) {
                    rlo = rhi = g->symbols[t].char_code;
                }
            }
            struct gstack sa = st;
            gs_advance_top(&sa);
            if (rlo > 0 && *nr < MAX_TRAN) {
                res[*nr].lo = 0;
                res[*nr].hi = rlo - 1;
                res[*nr].stack = sa;
                (*nr)++;
            }
            if (rhi < 0x10FFFF && *nr < MAX_TRAN) {
                res[*nr].lo = rhi + 1;
                res[*nr].hi = 0x10FFFF;
                res[*nr].stack = sa;
                (*nr)++;
            }
            break;
        }
        case OLM_GRAMMAR_RULE_REF: {
            gs_advance_top(&st);
            gs_push(&st, sym->rule_id, 0);
            uint32_t h = gs_hash(&st);
            int dup = 0;
            for (int vi = 0; vi < *nwh; vi++) {
                if (wh[vi] == h) { dup = 1; break; }
            }
            if (!dup && *nw < MAX_WORK) {
                if (*nwh < MAX_VIS) wh[(*nwh)++] = h;
                wl[*nw] = st;
                (*nw)++;
            }
            break;
        }
        case OLM_GRAMMAR_CHAR_ALT: {
            struct gstack st_adv = st;
            gs_advance_top(&st_adv);
            resolve_branch(g, st_adv, sym->rule_id, res, nr, wl, nw, wh, nwh);
            resolve_branch(g, st_adv, sym->char_code, res, nr, wl, nw, wh, nwh);
            break;
        }
    }
}

static int find_state(struct olm_grammar *g, const struct gstack *st) {
    for (int i = 0; i < g->n_states; i++) {
        if (g->states[i].stack_depth != st->depth) continue;
        int ok = 1;
        for (int j = 0; j < st->depth; j++) {
            if (g->states[i].rule_stack[2*j] != st->rules[j]) { ok = 0; break; }
            if (g->states[i].rule_stack[2*j+1] != st->poses[j]) { ok = 0; break; }
        }
        if (ok) return i;
    }
    return -1;
}

static int add_state(struct olm_grammar *g, const struct gstack *st) {
    if (g->n_states >= g->states_capacity) return -1;
    int id = g->n_states++;
    g->states[id].stack_depth = st->depth;
    g->states[id].element_pos = st->depth > 0 ? st->poses[st->depth - 1] : 0;
    for (int j = 0; j < st->depth; j++) {
        g->states[id].rule_stack[2*j] = st->rules[j];
        g->states[id].rule_stack[2*j+1] = st->poses[j];
    }
    return id;
}

static void add_trans(struct olm_grammar *g, uint32_t from, uint32_t to,
                      uint32_t lo, uint32_t hi) {
    if (g->n_transitions >= OLM_GRAMMAR_MAX_TRANSITIONS) return;
    for (int i = 0; i < g->n_transitions; i++) {
        struct olm_grammar_transition *t = &g->transitions[i];
        if (t->from_state == from && t->to_state == to) {
            if (lo < t->char_min && hi >= t->char_min - 1) t->char_min = lo;
            else if (t->char_min <= lo && lo <= t->char_max + 1) {
                if (hi > t->char_max) t->char_max = hi;
            } else if (lo <= t->char_max + 1 && hi >= t->char_min - 1) {
                if (lo < t->char_min) t->char_min = lo;
                if (hi > t->char_max) t->char_max = hi;
            }
            return;
        }
    }
    g->transitions[g->n_transitions].from_state = from;
    g->transitions[g->n_transitions].to_state = to;
    g->transitions[g->n_transitions].char_min = lo;
    g->transitions[g->n_transitions].char_max = hi;
    g->n_transitions++;
}

bool olm_grammar_compile(struct olm_grammar *g) {
    g->n_states = 0;
    g->n_transitions = 0;

    struct gstack st0;
    st0.depth = 0;
    gs_push(&st0, g->start_rule_id, 0);
    add_state(g, &st0);

    int *done = calloc(g->states_capacity, sizeof(int));
    if (!done) return false;

    for (int si = 0; si < g->n_states; si++) {
        if (done[si]) continue;
        done[si] = 1;

        struct gstack st;
        st.depth = g->states[si].stack_depth;
        for (int j = 0; j < st.depth; j++) {
            st.rules[j] = g->states[si].rule_stack[2*j];
            st.poses[j] = g->states[si].rule_stack[2*j+1];
        }

        struct gstack wl[MAX_WORK];
        int nw = 0;
        uint32_t vis[MAX_VIS];
        int nvis = 0;

        wl[0] = st;
        nw = 1;

        struct trans_result res[MAX_TRAN];
        int nr = 0;

        while (nw > 0) {
            struct gstack cur = wl[--nw];
            uint32_t h = gs_hash(&cur);
            int dup = 0;
            for (int vi = 0; vi < nvis; vi++) {
                if (vis[vi] == h) { dup = 1; break; }
            }
            if (dup) continue;
            if (nvis < MAX_VIS) vis[nvis++] = h;

            process_state(g, cur, res, &nr, wl, &nw, vis, &nvis);
        }

        for (int ti = 0; ti < nr; ti++) {
            int nid = find_state(g, &res[ti].stack);
            if (nid < 0) {
                nid = add_state(g, &res[ti].stack);
                if (nid < 0) continue;
            }
            add_trans(g, (uint32_t)si, (uint32_t)nid, res[ti].lo, res[ti].hi);
        }
    }

    free(done);
    return true;
}

static const char *token_text(const char *vt, int idx) {
    const char *p = vt;
    for (int i = 0; i < idx; i++) {
        while (*p) p++;
        p++;
    }
    return p;
}

bool olm_grammar_accepts_token(const struct olm_grammar *g, uint32_t state_id,
                                int32_t token, const int32_t *vocab_ids,
                                int n_vocab, const char *vocab_text) {
    (void)vocab_ids;
    (void)n_vocab;
    if (state_id >= (uint32_t)g->n_states) return false;
    const char *text = token_text(vocab_text, (int)token);
    uint32_t cur = state_id;
    while (*text) {
        int found = 0;
        uint32_t ch = (unsigned char)*text;
        for (int i = 0; i < g->n_transitions; i++) {
            if (g->transitions[i].from_state == cur &&
                ch >= g->transitions[i].char_min &&
                ch <= g->transitions[i].char_max) {
                cur = g->transitions[i].to_state;
                found = 1;
                break;
            }
        }
        if (!found) return false;
        text++;
    }
    return 1;
}

uint32_t olm_grammar_next_state(const struct olm_grammar *g, uint32_t state_id, uint32_t char_code) {
    for (int i = 0; i < g->n_transitions; i++) {
        if (g->transitions[i].from_state == state_id &&
            char_code >= g->transitions[i].char_min &&
            char_code <= g->transitions[i].char_max) {
            return g->transitions[i].to_state;
        }
    }
    return state_id;
}
