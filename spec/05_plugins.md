# QICF Spec Part 5: Go Plugins & Dynamic Verification Engine

This document defines the interface and verification protocols of the Go-based plugin system in **ollasm**.

## 1. Modular Architecture Separation
To ensure clean division of concerns and preserve safety, the runtime is separated into:
- **Affective/Semantic Layer (C/Rust Core)**: Manages real-time activations, VRAM tracking, token generation, and the underlying matrix computations.
- **Knowledge Layer (Go Plugins / Helper)**: An auxiliary helper running concurrently that manages external APIs, internet consensus, Model Context Protocol (MCP) integrations, and fact validation. The C core delegates conflict verification to this helper.
- *Code implementation*: [bridge.go](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/plugins/bridge.go) and [mcp.go](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/plugins/mcp.go).

## 2. Cross-Verification & Structured Ontology Check
When the core detects a knowledge conflict during live-training/inference, it invokes the Go verifier:
1. **Multi-Source Fetching**: The Go plugin queries multiple independent external networks or search endpoints.
2. **Consensus Threshold Verification**: Confirms facts only if verified by $N$ independent, trusted sources.
3. **Structured Ontology Rule Lookup**: Instead of brittle string matching, the plugin utilizes an **Ontology Database (`OntologyDB`)** storing concept graphs with predefined synonyms and antonyms. 
4. **Foundation Node Mapping**: The statement is cross-checked against **Immutable Foundation Nodes** (which map to foundational categories and concept rules). If the statement combines synonyms of a concept with its antonyms, a semantic contradiction is detected, and the conflict check fails.
5. **Logical Consistency Checks**: Ensures adjacent node relationships are not logically compromised.
- *Code implementation*: [verifier.go](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/plugins/verifier.go#L276) (via `OntologyDB.Check` and `Verifier.CheckAgainstFoundation`).

## 3. Semantic Distillation & Write-Back
- **Distillation**: The Go plugin extracts and distills raw web responses into a clean, structured semantic representation.
- **Write-Back**: The distilled facts are communicated back to the C core to perform on-disk Copy-on-Write updates to the targeted Core Knowledge Nodes.
- *Code implementation*: [distiller.go](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/plugins/distiller.go).

