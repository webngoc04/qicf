# Bidirectional Text Synthesis (Sandwich Generation)

Instead of relying solely on linear, left-to-right (autoregressive) token generation like traditional LLM runtimes (e.g., `llama.cpp`), **OLLASM** supports a bidirectional method called **Sandwich Generation** (Fill-in-the-Middle).

This method solves token interpolation by casting rays into the model's 3D coordinate knowledge grid.

---

## 1. How It Works

Sandwich generation is modeled as a ray intersection problem in a 3D coordinate space containing the model's parameters:

```text
       [Left Anchor Token]             [Right Anchor Token]
       (Context Prefix)                 (Context Suffix)
               │                                │
               ▼ (Cast Left Ray)                ▼ (Cast Right Ray)
               ╲                               ╱
                ╲                             ╱
                 ╲                           ╱
                  ▼                         ▼
                  [Closest Approach / Intersection]
                                │
                                ▼
                     Activate Knowledge Nodes
                      (Fill-in-the-middle tokens)
```

1. **Left Anchor**: Represents the last token of the context prefix.
2. **Right Anchor**: Represents the first token of the context suffix.
3. **3D Ray Casting**: The engine retrieves the embedding vectors for these two tokens, mapping them to coordinates $(x,y,z)$ in the model's 3D grid. It then projects two rays through the node space.
4. **Activation Collapse**: The nodes located closest to the intersection or closest point of approach between the two rays are activated ("glow"). The contents of these nodes guide the sampling of middle tokens.

---

## 2. Token Embedding Coordinate Mapping

In early specs, raw token IDs were used directly as coordinates, resulting in rays projecting outside the $0$ to $1000$ grid boundaries.

OLLASM now resolves this with **Coordinate Lookup via Token Embeddings**:
* Each token ID queries the $(x, y, z)$ position of its corresponding Core Knowledge Node.
* This ensures that semantically related concepts map closer together in the physical grid layout, aligning spatial proximity with semantic proximity.

---

## 3. CLI Command Usage

To run bidirectional sandwich generation:

```bash
./ollasm sandwich \
    --model model.qicf \
    --left "The weather today was nice" \
    --right "so I stayed indoors." \
    --max-tokens 32
```

The engine will trace the optimal path through the 3D space connecting the left and right context anchors and fill in the missing middle text (e.g. "but it started to rain").

---

## 4. Comparison with Llama.cpp Speculative Decoding

| Feature | Llama.cpp (Speculative Decoding) | OLLASM (Sandwich Generation) |
| :--- | :--- | :--- |
| **Generation Path** | Left-to-right only; validates draft model tokens. | Bidirectional (converging from prefix and suffix). |
| **Model Requirements** | Needs two distinct models (Draft + Target). | Uses a single model formatted with 3D coordinate layers. |
| **Primary Use Case** | Speeds up autoregressive inference. | True context insertion, text editing, translation fill-in. |
