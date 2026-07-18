# QICF Spec Part 15: Autoregressive Token Generation & SSE Streaming

This document specifies the implementation design for the autoregressive token generation loop, decoding sampling methods, and Server-Sent Events (SSE) streaming API inside the **ollasm** Rust orchestrator.

---

## 1. Autoregressive Generation Loop Architecture

To generate coherent textual output, the orchestrator must run the model's inference engine iteratively. The output token predicted at step $t$ is appended to the prompt context to predict the token at step $t+1$.

### A. Execution Workflow
1.  **Prompt Tokenization**: Convert the input prompt string into a sequence of integer Token IDs.
2.  **Context Setup**: Map the prompt token IDs to coordinate locations in the QICF model coordinate grid via embedding lookup.
3.  **Iterative Forward Pass**:
    *   Cast activation rays from the current context state into the 3D model grid.
    *   Run Vulkan ray-query/software BVH to find active "glowing" Knowledge Blocks.
    *   Dispatch optimized ASM / GLSL matmul kernels to compute logits.
4.  **Logit Sampling**: Extract the output logit vector for the next token position, apply sampling algorithms, and select the final Token ID.
5.  **Stop Check**: Exit loop if the token predicted matches `EOS_TOKEN` (End of Sequence) or generation reaches `max_tokens`.
6.  **Context Append**: Append the predicted Token ID to the active generation context and repeat from step 3.

---

## 2. Logit Sampling Methods

The engine implements a comprehensive sampling pipeline with 17 configurable samplers (see [Part 19: Sampling System](19_sampling_system.md) for full details). Samplers are applied in order: bias → penalties → temperature → top-k → softmax → top-p → min-p → typical → mirostat → xtc → dry → sample.

### A. Core Samplers
- **Temperature scaling**: $p_i = e^{z_i / T} / \sum e^{z_j / T}$ (T→0 = greedy, T→∞ = uniform)
- **Top-K**: Keep only top K logits, discard tail.
- **Top-P (nucleus)**: Keep smallest set with cumulative probability ≥ P.
- **Min-P**: Keep tokens with probability ≥ min_p × max_prob.
- **Typical**: Keep tokens within entropy-based typicality threshold.

### B. Advanced Samplers
- **Mirostat v2**: Adaptive entropy-based temperature control targeting a perplexity tau.
- **XTC** (eXclude Top Context): With probability P, exclude tokens above threshold and sample from remainder.
- **DRY**: Penalize repeating n-gram patterns to reduce loops.
- **Repetition/Frequency/Presence penalties**: Scale logits of previously seen tokens.
- **Logit bias**: Add/subtract fixed values from specific token logits.
- **Top-n-Sigma**: Keep tokens within n standard deviations of the mean logit.

---

## 3. Server-Sent Events (SSE) Streaming API

For modern, low-latency chatbot UIs, the server must stream tokens to the client as they are generated using HTTP chunked transfer coding and Server-Sent Events (SSE).

### A. REST Endpoint Design
*   **Path**: `POST /v1/chat/completions`
*   **Request JSON Payload**: Exposes `"stream": true` configuration.
*   **Response Header**: `Content-Type: text/event-stream`

### B. SSE Chunk Payload Structure
Each chunk must be formatted as:
```text
data: {"id":"chatcmpl-123","object":"chat.completion.chunk","created":1689000000,"model":"ollasm-default","choices":[{"index":0,"delta":{"content":"word"},"finish_reason":null}]}
```
When the loop finishes, the server sends:
```text
data: {"id":"chatcmpl-123","object":"chat.completion.chunk","created":1689000000,"model":"ollasm-default","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

### C. Rust Implementation Blueprint
Using Axum's `Sse` wrapper and `tokio::sync::mpsc` channel:
```rust
use axum::response::sse::{Event, Sse};
use futures_util::stream::Stream;
use std::convert::Infallible;

pub async fn chat_completion_stream(
    State(st): State<AppState>,
    Json(req): Json<ChatRequest>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let (tx, rx) = tokio::sync::mpsc::channel(100);
    
    tokio::spawn(async move {
        // Run autoregressive generation loop
        while let Some(token) = generate_next_token() {
            let chunk = ChatCompletionChunk::new(token);
            if tx.send(Ok(Event::default().json_data(&chunk).unwrap())).await.is_err() {
                break; // Client disconnected
            }
        }
        tx.send(Ok(Event::default().data("[DONE]"))).await.ok();
    });
    
    Sse::new(tokio_stream::wrappers::ReceiverStream::new(rx))
}
```
