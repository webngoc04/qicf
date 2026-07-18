# QICF Spec Part 6: User & Developer Interfaces

This document defines the interface endpoints and command-line specifications for the **ollasm** orchestrator (Rust).

## 1. Command Line Interface (CLI)

### Inference Commands
- `ollasm run --model <qicf_path> --prompt "<text>" [--temperature 0.8] [--top_k 40] [--top_p 0.9] [--max_tokens 256]`: Generate text with configurable sampling.
- `ollasm chat --model <qicf_path> [--template llama3] [--max_tokens 256] [--temperature 0.8]`: Interactive chat session with template-based prompt formatting.
- `ollasm sandwich --model <qicf_path> --left "<text>" --right "<text>" --middle <N>`: Bidirectional sandwich generation between two context anchors.

### Model Management
- `ollasm compile --input <model_path> --output <qicf_path> [--grid_scale 1000]`: Converts GGUF/SafeTensors to QICF.
- `ollasm inspect --model <qicf_path> [--verbose]`: Visualize B-Tree index, nodes, blocks, and checksums.
- `ollasm train --model <qicf_path> --data <dataset> --steps <N>`: Live-training loop with CoW checkpointing.

### Tokenization & Grammar
- `ollasm tokenize --model <qicf_path> --text "<text>"`: Tokenize text using model's vocabulary (BPE/SPM) and show roundtrip verification.
- `ollasm grammar-check --grammar <file.gbnf>`: Parse and compile a GBNF grammar file to validate syntax.

### Utility
- `ollasm list-templates`: List all built-in chat templates.
- `ollasm benchmark [--cpu] [--gpu] [--memory]`: Run performance diagnostics.

## 2. API Server
The Rust orchestrator embeds a high-performance HTTP and gRPC server:

### OpenAI-Compatible REST API
- **Endpoint**: `POST /v1/chat/completions` (set `"stream": true` for SSE streaming)
- **Sampling parameters**: `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `frequency_penalty`, `presence_penalty`
- **Chat template**: Server accepts `--chat-template <name>` flag for built-in template formatting (llama3, chatml, mistral, etc.)
- **Endpoint**: `GET /v1/models` — list loaded models
- **Endpoint**: `GET /health` — health check

### gRPC API
- `ChatCompletion`: bidirectional streaming for low-latency inference.
- `TrainStream`: real-time training feedback with CoW snapshot events.
- `GlowVisualize`: node activation visualization in 3D grid space.
