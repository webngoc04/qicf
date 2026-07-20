# OLLASM Installation & Usage Guide

This guide describes how to run models, use the CLI, host API endpoints, and configure the interactive training dashboard.

---

## 1. Model Formats

OLLASM supports **two model formats**:

### A. GGUF Models (Direct Inference)
Place your GGUF model file (e.g., `llama-1b.gguf`) in the project root. The inference engine loads LLaMA-family GGUF models directly — no conversion needed.

### B. QICF Models (3D Knowledge Format)
OLLASM's custom **QICF (Quantized Interactive Content Format)** enables 3D spatial knowledge organization. Convert GGUF to QICF:
```bash
./ollasm compile --input model.gguf --output model.qicf --grid-scale 1000
```

---

## 2. CLI Usage & Command Reference

Run the `./ollasm` binary from the target release folder:

### A. Single Generation Mode (`run`)
Generate tokens with real model inference:
```bash
./ollasm run --model llama-1b.gguf --prompt "Why is the sky blue?" --max-tokens 128 --temperature 0.7
```
The engine loads the GGUF model, tokenizes the prompt via the model's own vocabulary, runs autoregressive inference, and decodes the output.

### B. Interactive Terminal Chat (`chat`)
Launch an interactive chat session with chat template support:
```bash
./ollasm chat --model llama-1b.gguf --template llama3
```
Type messages, receive streaming responses. `/bye` to quit.

### C. Tokenize / Inspect Vocabulary (`tokenize`)
View how text is tokenized by the model's vocabulary:
```bash
./ollasm tokenize --model llama-1b.gguf --text "Hello, world!"
```

### D. Inspect Model Metadata (`inspect`)
View QICF model structure (blocks, nodes, domain tags):
```bash
./ollasm inspect --model model.qicf
```

### E. Copy-on-Write Live-Training (`train`)
Apply new text corpora to QICF model nodes using atomic CoW patches:
```bash
./ollasm train --model model.qicf --data multilingual_corpus.txt --steps 50
```

### F. Convert GGUF to QICF (`compile`)
Project GGUF weights into 3D QICF knowledge blocks:
```bash
./ollasm compile --input model.gguf --output model.qicf --grid-scale 1000
```

---

## 3. Host an OpenAI-Compatible API Server

OLLASM includes a built-in HTTP server with SSE streaming matching the OpenAI API:

Start the API server (default port 8080):
```bash
./ollasm serve --model llama-1b.gguf --port 8080
```

### Example API Request (cURL):
```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-1b.gguf",
    "messages": [{"role": "user", "content": "Tell me a joke."}],
    "stream": true
  }'
```

---

## 4. Web Dashboard & Dataset Crawler

To start real-time crawling and live-training with a visual interface:

1. Launch the Python dashboard:
   ```bash
   python3 dashboard.py
   ```
2. Open your browser and navigate to [http://localhost:8080](http://localhost:8080).
3. From the dashboard, you can:
   - Crawl fresh multilingual datasets from Hugging Face.
   - Monitor active CoW snapshots and commit metrics.
   - Watch live training logs streamed via SSE.
