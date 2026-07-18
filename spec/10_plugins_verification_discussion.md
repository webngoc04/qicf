# QICF Spec Part 10: Go Plugin Consensus & Logical Verification Gaps

This document analyzes the gap in logical cross-verification against Immutable Foundation Nodes in the Go plugin verifier.

## 1. The Verification Gap
In [verifier.go](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/plugins/verifier.go#L211):
* Verification against foundation nodes (axioms) is currently implemented using simple, brittle string matching (e.g. `strings.Contains`).
* This cannot handle actual semantic contradictions, logical reasoning, or linguistic variations, leading to false positives/negatives.

---

## 2. Selected Architectural Design: Separation of Affective/Semantic Core and Auxiliary Knowledge Layer

We have decided to separate the model's core into two distinct, modular layers:
1. **Affective/Semantic Layer (C/Rust Core)**: Handles emotion, semantics, spatial ray activation routing, and token generation templates.
2. **Knowledge Layer (Go Plugins / Helper)**: Acts as an auxiliary helper ("supporting hand") that communicates strictly with the Knowledge structures of the model.

### A. Go Plugin Role
The Go subsystem operates purely on the **Knowledge** domain. When the core encounters a conflict:
* It delegates the facts to the Go helper.
* The Go helper performs multi-source internet validation, consensus verification, and cross-checks the facts against the static **Immutable Foundation Nodes**.
* The Go helper then writes clean, verified knowledge back into the model's Core Knowledge Nodes using Copy-on-Write (CoW).

### B. Implementation Impact
* **Brittle logic replacement**: The simple string-matching inside `CheckAgainstFoundation` in the Go verifier will be replaced by a structured ontology database mapping, allowing Go to lookup semantic knowledge rules without needing access to the core's active memory or neural affective states.

