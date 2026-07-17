# QICF Spec Part 6: User & Developer Interfaces

This document defines the interface endpoints and command-line specifications for the **ollasm** orchestrator (Rust).

## 1. Command Line Interface (CLI)
The CLI allows users to compile models, run benchmarks, inspect files, and execute local training:

### Commands (Proposed)
- `ollasm compile --input <model_path> --output <qicf_path>`: Converts GGUF or SafeTensors to QICF using 2D-to-3D volumetric projection.
- `ollasm run --model <qicf_path> --prompt "<prompt_text>"`: Queries the model directly in the terminal.
- `ollasm train --model <qicf_path> --data <dataset_path>`: Initiates a live-training loop on the QICF file.
- `ollasm inspect --model <qicf_path>`: Visualizes the B-Tree index, active nodes, AABB bounding boxes, and checksum integrity.

## 2. API Server
The Rust orchestrator embeds a high-performance HTTP and gRPC server:

### OpenAI-Compatible REST API
- Exposes standard chat completion endpoint: `POST /v1/chat/completions` (set `"stream": true` for SSE streaming).

### gRPC API
- Offers bi-directional streaming for low-latency queries and real-time training feedback.
- Allows real-time visualization of activated "glowing" clusters.
