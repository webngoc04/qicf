# QICF Spec Part 22: Batch Processing & Sequence Management

This document specifies the batch processing system in **ollasm** for managing multiple inference sequences efficiently.

## 1. Architecture

Two complementary structures:

### Batch (`olm_batch`)
A flat array of cells, each containing `(token, seq_id, pos, embd_flag)`. Used for submitting work to the inference engine.

### Sequence (`olm_sequence`)
A growable array of tokens with a sequence ID. Tracks generation history for each conversation/session.

## 2. Batch Operations

| Function | Description |
|---|---|
| `olm_batch_add` | Add a token cell to the batch |
| `olm_batch_clear` | Reset batch to empty |
| `olm_batch_remove_seq` | Remove all cells for a sequence ID |
| `olm_batch_copy_seq` | Duplicate a sequence's cells |
| `olm_batch_count_seq` | Count cells belonging to a sequence |
| `olm_batch_last_token` | Get last token for a sequence |

## 3. Sequence Operations

| Function | Description |
|---|---|
| `olm_seq_push` | Append a token |
| `olm_seq_clear` | Reset to empty |
| `olm_seq_copy_from` | Deep copy from another sequence |
| `olm_seq_keep` | Keep first N tokens, discard rest |

## 4. Usage Pattern

```rust
let batch = Batch::new(4096);
let seq = Sequence::new(0, 2048);

// Add tokens to batch
batch.add(token_id, 0/*seq*/, position, false);

// Run inference with batch
// ... (proprietary engine call)

// Track generated tokens
seq.push(generated_token);
```

## 5. Implementation

- **C core**: `ollasm-core/src/core/ollasm-batch.c` / `ollasm-batch.h`
- **Rust FFI**: `ollasm-core/src/orchestrator/src/batch.rs`
- Dynamic capacity: arrays grow by doubling when full.
- Maximum 128 sequences, 4096 tokens per batch.
