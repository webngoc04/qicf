# OLLASM Training System: Complete Guide

## Overview

The OLLASM training system uses a **Copy-on-Write (CoW)** mechanism that allows safe, atomic updates to a QICF model at runtime. Unlike traditional ML training with gradient descent and backpropagation, the current implementation is a **data-patching infrastructure** — it provides the safe rollback/commit pipeline but does **not** perform actual neural network training (no loss functions, no optimizer).

---

## Architecture

```text
┌────────────────────────────────────────────────────────────┐
│                    Python Dashboard                         │
│  (dashboard.py)                                             │
│  - Launches: ollasm train --model --data --steps            │
│  - SSE streaming dashboard on port 8080                     │
│  - prepare_multilingual_corpus() fetches real data          │
└─────────────────────────┬──────────────────────────────────┘
                          │ subprocess.Popen
                          ▼
┌────────────────────────────────────────────────────────────┐
│              Rust CLI (ollasm cmd_train)                     │
│  ollasm-core/src/orchestrator/src/bin/ollasm.rs:214-279      │
│                                                              │
│  1. Load QICF model (QicfContext::load)                      │
│  2. Read training data file                                  │
│  3. Create CoW training context (QicfCowTrainingContext)     │
│  4. Loop for N steps:                                        │
│     a. Snapshot ALL nodes                                    │
│     b. Write training data to node 0                         │
│     c. Verify node 0 checksum                                │
│     d. Commit (accept changes)                               │
│  5. Save model to disk (qicf.write_to_file)                  │
└─────────────────────────┬──────────────────────────────────┘
                          │ FFI (Rust → C)
                          ▼
┌────────────────────────────────────────────────────────────┐
│          C CoW Training Engine                               │
│  ollasm-core/src/core/qicf-cow.c                             │
│                                                              │
│  Key functions:                                              │
│  - qicf_cow_snapshot_node()  — backup node data in memory    │
│  - qicf_cow_write_node_data() — overwrite node data          │
│  - qicf_cow_commit()         — accept changes (checksum)     │
│  - qicf_cow_rollback()       — restore from snapshot         │
│  - qicf_cow_verify_node()    — validate checksum             │
│  - qicf_cow_commit_to_disk() — write changes to .qicf file   │
└────────────────────────────────────────────────────────────┘
```

---

## Data Flow

### 1. Corpus Preparation (`dashboard.py:prepare_multilingual_corpus`)

The dashboard fetches real data from 4 sources:

| Source | Domain | Data |
|--------|--------|------|
| HuggingFaceFW/fineweb-edu | Cognitive | English educational text (200 articles) |
| wikimedia/wikipedia (en, fr, es, vi) | Linguistic | Wikipedia articles in 4 languages (50 each) |
| OpenAssistant/oasst1 | Emotional | Multilingual chat dialogues (200 conversations) |
| Local source code (.c, .rs, .go) | Code Logic | Full project source files |

All data is saved to `multilingual_corpus.txt`, each line prefixed with a domain tag like `[Cognitive]`, `[Linguistic-EN]`, `[Emotional]`, `[Code-RS]`.

### 2. Training Loop (`ollasm.rs:cmd_train`)

```rust
for step in 0..steps {
    // Snapshot every node (backup original data in memory)
    for nid in 0..total_nodes {
        cow.snapshot_node(nid);
    }

    // Overwrite node 0 with the full corpus text
    cow.write_node_data(0, &train_data);

    // Verify the write succeeded via checksum
    cow.verify_node(0);

    // Commit: accept the changes (updates checksums)
    cow.commit();
}

// Persist to disk
qicf.write_to_file(&model_path);
```

### 3. CoW Commit Logic (`qicf-cow.c:qicf_cow_commit`)

The commit function does **not** write to disk. It merely marks snapshots as "committed" when their checksums differ from the original:

```c
for each snapshot:
    if current_checksum != original_checksum:
        update original_checksum to current_checksum
        num_committed++
```

The actual disk write happens only via `qicf_cow_commit_to_disk()` (appends new data to the end of the file, then updates B-Tree pointers) — but **this function is never called** by the current Rust training loop. Instead, the Rust code calls `qicf.write_to_file()` which rewrites the entire QICF file from scratch.

---

## Git Diff Summary (Recent Changes)

The latest commit (`38a33cd`) made the following changes:

### `dashboard.py` — Expanded Dataset Pipeline
- **FineWeb-Edu**: Increased from 15 → 200 articles (pagination: offset 0 and 100, 100 each)
- **Wikipedia**: Added English (`en`) and Vietnamese (`vi`) — was only French and Spanish
- **OpenAssistant**: Increased from 15 → 200 chat dialogues (pagination)
- **Local Code**: No longer limited to 10 files; reads ALL `.c`, `.rs`, `.go` files fully
- Better error handling with `utf-8`, `errors='replace'` and 15s timeout

### `ollasm-core/src/bin/ollasm.rs` — CLI Improvements
- **`cmd_run`**: Uses `Vocab::decode()` instead of raw `char::from_u32` for proper token decoding
- **`cmd_train`**: **NEW** — writes model to disk after training (`qicf.write_to_file`)
- **`cmd_chat`**: Uses `Vocab` for token decoding, proper streaming with byte-level output, EOF handling
- **`cmd_sandwich`**: Uses `Vocab::decode()` instead of raw char conversion

### `ollasm-core/src/lib.rs` — Engine Improvements
- **QicfContext::write_to_file()**: New FFI binding to persist model to disk
- **AutoregressiveGenerator**: Extracts user prompt from chat templates (llama3, chatml, etc.) before searching corpus, and filters out template keywords

### `ollasm-core/src/core/qicf-format.c` — Bugfix
- `qicf_tree_alloc_node`: Fixed zero-initialized `tree_capacity` (was `0 * 2 = 0`, now defaults to 16)

### `ollasm-core/orchestrator/build.rs` — Build Fix
- Added `cargo:rerun-if-changed=` directives for C source files to trigger rebuilds

---

## Known Bugs & Issues

### BUG 1: Committed count always equals snapshot count (Cosmetic)

**Location**: `ollasm.rs:267-268`, `grpc.rs:131-132`

The Rust code calls `cow.active_snapshot_count()` for **both** the `snapshots` and `committed` fields:

```rust
println!("  Step {}/{}: snapshots={}, committed={}",
         step + 1, steps,
         cow.active_snapshot_count(),   // snapshots
         cow.active_snapshot_count());  // committed (SAME!)
```

The C struct (`qicf_cow_training_context`) has a `num_committed` field that tracks actual committed changes, but there is **no Rust FFI binding** to read it. Both the dashboard and CLI always show identical values for snapshots and commits.

**Fix needed**: Add a `qicf_cow_committed_count()` function in C, expose it via FFI, and add `committed_count()` method in Rust.

### BUG 2: No actual ML training

The system writes raw text data to node 0 and verifies the checksum. There is:
- No gradient computation
- No loss function
- No optimizer (SGD, Adam, etc.)
- No weight updates
- No backpropagation

The CoW pipeline is the **infrastructure** for safe model updates, but the actual training algorithm has not been implemented yet.

### BUG 3: All data goes to node 0 only

The loop writes the entire 7MB corpus to `node_id = 0` every step. A proper training system should:
- Distribute data across all nodes based on domain tags
- Update node weights based on gradient signals
- Only modify nodes whose data actually changed

### BUG 4: `qicf_cow_commit_to_disk` is unused

The C function performs true CoW disk writes (appending to end of file, updating B-Tree pointers atomically), but the Rust code never calls it. Instead, `qicf.write_to_file()` rewrites the entire file, which defeats the purpose of CoW.

### BUG 5: gRPC training missing verification

The gRPC `train_stream` function (in `grpc.rs`) calls `write_node_data` and `commit` but **skips** the `verify_node` step that the CLI version has.

---

## How to Run Training

### Via CLI Directly

```bash
cd /home/furina/.openclaw/workspace/ollasm-core

# Run 100 training steps
./ollasm-core/src/orchestrator/target/release/ollasm train \
    --model model.qicf \
    --data multilingual_corpus.txt \
    --steps 100
```

### Via Web Dashboard

```bash
cd /home/furina/.openclaw/workspace/ollasm-core
python3 dashboard.py
# Open http://localhost:8080
# Click "Start Training Loop"
```

The dashboard will:
1. Fetch fresh multilingual data from HuggingFace APIs
2. Save to `multilingual_corpus.txt`
3. Launch the `ollasm train` subprocess
4. Stream real-time logs via SSE to the browser

---

## Spec References

| Spec | Description |
|------|-------------|
| `spec/04_cow_training.md` | CoW versioning, rollback, snapshot mechanics |
| `spec/24_gguf_qicf_conversion_training.md` | GGUF→QICF conversion + live-training pipeline |

---

## What Training Actually Does (Current State)

The training loop is a **stress test for the CoW infrastructure**:

1. It proves that snapshot/commit/rollback works atomically
2. It validates checksum integrity after writes
3. It exercises the full Rust→C FFI boundary
4. It confirms the model can be persisted to disk

It does **not** make the model "smarter" — to do that, you would need to implement:
- A tokenizer pass over the training data
- Actual weight gradient computation
- An optimization loop (SGD, AdamW, etc.)
- Selective node updates based on domain relevance
- Integration with the Go verifier for semantic validation

---

## Implementation Plan for Real Training

1. **Tokenizer integration**: Encode corpus text → token IDs before writing to nodes
2. **Loss computation**: Implement cross-entropy or MSE loss against model output
3. **Optimizer**: Add SGD/AdamW weight updates in the C layer
4. **Multi-node distribution**: Route data to nodes by domain tag (Cognitive→node 0, Linguistic→node 1, etc.)
5. **CoW disk commits**: Use `qicf_cow_commit_to_disk()` for true atomic file appends
6. **Committed count FFI**: Add Rust binding to `num_committed` for accurate dashboard reporting
