# QICF Spec Part 18: Vocabulary & Tokenizer System

This document specifies the tokenizer subsystem that converts between text strings and token ID sequences for **ollasm**.

## 1. Architecture

The tokenizer has two layers:
- **C core** (`ollasm-vocab.h` / `ollasm-vocab.c`): Fast vocabulary storage, BPE merge ranking, byte-level encoding/decoding.
- **Rust wrapper** (`vocab.rs`): Safe FFI bindings, high-level encode/decode API.

## 2. Vocabulary Types

```c
enum olm_vocab_type {
    OLM_VOCAB_NONE = 0,
    OLM_VOCAB_BPE  = 1,    // GPT-2 style Byte-Pair Encoding
    OLM_VOCAB_SPM  = 2,    // SentencePiece Unigram
    OLM_VOCAB_WPM  = 3,    // WordPiece
    OLM_VOCAB_UGM  = 4,    // Unigram
    OLM_VOCAB_RWKV = 5,    // RWKV tokenizer
};
```

Each token stores its ID, UTF-8 text, score, and attributes. Special tokens (BOS, EOS, EOT, SEP, NL, PAD, MASK, FIM pre/suf/mid) are tracked for use in generation.

## 3. Encoding Algorithms

### BPE Encoding
1. Split input text into individual byte tokens (`<0x00>` through `<0xFF>`).
2. Iteratively merge the highest-ranked adjacent pair using stored BPE ranks.
3. Merged tokens are concatenated and looked up in the vocabulary.

### SentencePiece / Unigram Encoding
1. Longest-prefix match against the vocabulary at the current position.
2. Fallback to byte-level tokenization for unknown characters.

## 4. Decoding

Token IDs are mapped back to text via the vocabulary lookup. Byte tokens are expanded from their `<0xXX>` representation, and the byte stream is decoded as UTF-8 with replacement character (`U+FFFD`) for invalid sequences.

## 5. Special Tokens

| Token | Usage |
|---|---|
| BOS | Beginning of sequence |
| EOS | End of sequence / stop generation |
| EOT | End of turn (chat) |
| SEP | Separator |
| FIM pre/suf/mid | Fill-in-the-Middle boundaries |

## 6. Implementation

- **Hash table**: FNV-1a hash, linear probing, 0.72 load factor, auto-rehash doubling.
- **BPE ranks**: Stored as (left_id, right_id, priority) triples with dedup.
- **Reference**: `ollasm-core/src/core/ollasm-vocab.c`, `ollasm-core/src/orchestrator/src/vocab.rs`
