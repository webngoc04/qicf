# Go Plugins & Knowledge Verification Engine

While `llama.cpp` uses standard "Function Calling" to execute external tools and integrates `llguidance` to constrain output formats, **OLLASM** implements a concurrent **Knowledge Verification Engine** written in Go.

The Go subsystem interacts with the core C/Rust layers using the Model Context Protocol (MCP) and FFI.

---

## 1. Modular Architecture Layering

For performance isolation and stability, the runtime separates duties:

1. **Affective/Semantic Layer (C/Rust Core)**: Manages model loading, matrix multiplication, token streaming, and GPU VRAM dispatching.
2. **Knowledge Layer (Go Plugins / Helper)**: Acts as an auxiliary helper that connects to the internet (Brave, Tavily, Google), checks the Model Context Protocol, and verifies facts.

```text
 ┌──────────────────────────────────────────────────────────┐
 │                     C/Rust Core                          │
 │     (Quantization, token sampling, VRAM dispatch)        │
 └──────────────────────────┬───────────────────────────────┘
                            │ FFI Verification Invoke
                            ▼
 ┌──────────────────────────────────────────────────────────┐
 │                     Go Verifier Plugin                   │
 │  - Query Search API: Tavily, Brave, Google CSE           │
 │  - Knowledge graph validation (OntologyDB)               │
 │  - Distillation of raw results (Semantic Distillation)   │
 └──────────────────────────┬───────────────────────────────┘
                            │ CoW Write-Back updates
                            ▼
 ┌──────────────────────────────────────────────────────────┐
 │                 Copy-on-Write (CoW)                      │
 │    (Atomically updates the targeted Knowledge Nodes)     │
 └──────────────────────────────────────────────────────────┘
```

---

## 2. Fact Verification & Consensus Protocol

If the C/Rust core identifies a potential knowledge conflict (e.g. during live-training or in-context generation), it passes the statement to the Go verifier:

1. **Multi-Source Fetching**: The Go plugin queries Brave, Tavily, and Google CSE endpoints in parallel.
2. **Consensus Threshold**: A fact is confirmed only if a minimum number of independent sources ($N$) validate the statement.
3. **Ontology Checking**: Rather than performing rigid string matching, the verifier matches statements against a **Concept Graph (`OntologyDB`)** containing predefined concept groups, synonyms, and antonyms.
4. **Immutable Foundation Nodes**: Statements are cross-checked against fundamental nodes (axioms). If a statement combines synonyms of a concept with its antonyms (e.g., asserting a contradiction), the verification check fails.

---

## 3. Semantic Distillation & Write-Back

After validation:
* **Semantic Distillation**: The Go helper parses the verified raw web content into a structured semantic representation.
* **Copy-on-Write Write-Back**: The distilled facts are written back to the C core to update the targeted Core Knowledge Nodes inside the `.qicf` file using atomic append writes.

---

## 4. API Configuration

To enable Go verifier search integrations, set the following environment variables:

```bash
# Export search provider API keys
export OLLASM_TAVILY_API_KEY="your-tavily-key"
export OLLASM_BRAVE_API_KEY="your-brave-key"

# Configure minimum consensus sources
export OLLASM_CONSENSUS_THRESHOLD=2
```
