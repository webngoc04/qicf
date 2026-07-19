# OLLASM Installation & Usage Guide

This guide describes how to obtain quantized QICF models, run inferences via CLI, host API endpoints, and configure the interactive training web dashboard.

---

## 1. Prepare QICF Models

OLLASM uses the custom **QICF (Quantized Interactive Content Format)** format instead of GGUF. QICF files contain a B-Tree index structure for fast, random access to localized knowledge domains (Linguistic, Cognitive, and Emotional).

Place your model file (e.g., `model.qicf` or `llama-1b.qicf`) in the project root directory.

---

## 2. CLI Usage & Command Reference

Run the `./ollasm` binary from the target release folder or the linked location:

### A. Inspect Model Metadata (`inspect`)
View model parameters, embed dimensions, number of blocks, and node metrics:
```bash
./ollasm inspect --model model.qicf
```

### B. Single Generation Mode (`run`)
Generate tokens with advanced sampler parameters:
```bash
./ollasm run --model model.qicf --prompt "Why is the sky blue?" --max-tokens 128 --temp 0.7
```

### C. Interactive Terminal Chat (`chat`)
Launch an interactive chat session:
```bash
./ollasm chat --model model.qicf
```

### D. Copy-on-Write Live-Training (`train`)
Apply new text corpora to model nodes using atomic CoW patches:
```bash
./ollasm train --model model.qicf --data multilingual_corpus.txt --steps 50
```

---

## 3. Host an OpenAI-Compatible API Server

OLLASM includes a built-in HTTP server written in Rust, supporting server-sent event (SSE) streaming matching the OpenAI API specifications:

Start the API server (default port 8080):
```bash
./ollasm server --model model.qicf --port 8080
```

### Example API Request (cURL):
```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "model.qicf",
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
