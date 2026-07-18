# QICF Spec Part 20: GBNF Grammar & Constrained Generation

This document specifies the GBNF (GGML BNF) grammar system in **ollasm** for constraining LLM output to structured formats.

## 1. Overview

The grammar system allows users to define formal grammars that restrict token generation. Only tokens that would produce valid output according to the grammar are accepted. This is useful for:
- JSON output generation
- Code generation with correct syntax
- Structured data extraction
- Following specific formats/templates

## 2. GBNF Grammar Format

```bnf
root ::= expr
name ::= expr
```

### Expression Types
| Syntax | Meaning |
|---|---|
| `a b` | Sequence: a followed by b |
| `a \| b` | Alternate: either a or b |
| `a?` | Optional: zero or one of a |
| `a*` | Repeat: zero or more of a |
| `a+` | One or more of a |
| `( a )` | Group |
| `'x'` | Literal character |
| `"hello"` | Literal string |
| `[a-z]` | Character range |
| `[abc]` | Character set |
| `[^abc]` | Negated character set |
| `rule_name` | Reference to another rule |

### Example: JSON Grammar
```bnf
root ::= object
object ::= '{' pair (',' pair)* '}' | '{' '}'
pair ::= string ':' value
string ::= '"' [^"]* '"'
value ::= string | number | object | array | 'true' | 'false' | 'null'
array ::= '[' value (',' value)* ']' | '[' ']'
number ::= '-'? [0-9]+ ('.' [0-9]+)?
```

## 3. DFA Compilation

The grammar is compiled into a Deterministic Finite Automaton (DFA):
1. **Parse**: Recursive descent parser builds an AST of rules and elements.
2. **State Construction**: Each state is a stack of (rule_id, element_position) pairs.
3. **Transition Table**: For each state, compute legal next characters and target states.
4. **Token Acceptance**: A token is valid if every character in its text follows valid transitions.

## 4. Integration with Generation

During generation:
1. For each candidate token, decode to text and check against the grammar DFA.
2. Only accept tokens whose characters all follow valid transitions.
3. Advance grammar state by each accepted token's text.
4. When grammar reaches a terminal state, generation is complete.

## 5. Implementation

- **C core**: `ollasm-core/src/core/ollasm-grammar.c` — parser, DFA compiler, acceptance checker.
- **Rust wrapper**: `ollasm-core/src/orchestrator/src/grammar.rs` — safe FFI bindings.
- **CLI**: `ollasm grammar-check --grammar <file.gbnf>` to validate grammar files.
