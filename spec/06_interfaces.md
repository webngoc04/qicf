# QICF Spec Part 6: User & Developer Interfaces

This document defines the interface endpoints and command-line specifications for the **olllasm** orchestrator (Rust).

## 1. Command Line Interface (CLI)
The CLI allows users to compile models, run benchmarks, inspect files, and execute local training:

### Commands (Proposed)
- `olllasm compile --input <model_path> --output <qicf_path>`: Converts GGUF or SafeTensors to QICF using 2D-to-3D volumetric projection.
- `olllasm run --model <qicf_path> --prompt "<prompt_text>"`: Queries the model directly in the terminal.
- `olllasm train --model <qicf_path> --data <dataset_path>`: Initiates a live-training loop on the QICF file.
- `olllasm inspect --model <qicf_path>`: Visualizes the B-Tree index, active nodes, AABB bounding boxes, and checksum integrity.

## 2. API Server
The Rust orchestrator embeds a high-performance HTTP and gRPC server:

### OpenAI-Compatible REST API
- Exposes standard chat completion endpoints: `POST /v1/chat/completions`.
- Supports streaming of tokens and activation parameters.

### gRPC API
- Offers bi-directional streaming for low-latency queries and real-time training feedback.
- Allows real-time visualization of activated "glowing" clusters.
