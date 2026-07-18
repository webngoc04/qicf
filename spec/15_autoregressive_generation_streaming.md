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

Rather than always choosing the highest probability token (which leads to repetitive, robotic text), the engine implements three classic sampling parameters:

### A. Temperature Scaling
Logits are scaled before applying Softmax to control output randomness:
$$p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$
*   $T \to 0$: Becomes deterministic (greedy search).
*   $T \to \infty$: Becomes uniform random.

### B. Top-K Sampling
Sort logits in descending order and keep only the top $K$ candidates. Set all other logit values to $-\infty$. This prevents the sampler from choosing highly improbable tail tokens.

### C. Top-P (Nucleus) Sampling
Sort logits in descending order, calculate cumulative probabilities, and keep the smallest subset of tokens whose cumulative sum exceeds threshold $P$ (e.g., $P = 0.90$). This dynamically expands or contracts the search space based on the model's confidence.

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
