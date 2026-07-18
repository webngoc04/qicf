# QICF Spec Part 9: DNA/RNA-like Sandwich Generation & Coordinate Mapping Gaps

This document analyzes the coordinate mapping and projection gaps in the bidirectional "sandwich" synthesis implementation (`qicf-exec.c` and the CPU/GPU ray cast routing logic).

## 1. The Coordinate Mapping Problem

In the bidirectional "sandwich" synthesis design:
* Two rays are cast from the Left Anchor Context and Right Anchor Context respectively.
* The intersection or point of closest approach in the 3D model space determines which Knowledge Nodes "glow" (activate) to fill in the intermediate tokens.

However, in the current implementation (inside [qicf-exec.c](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-exec.c#L381)):
```c
float dist_left = ray_node_intersection_distance(ctx,
    ctx->sandwich_left_anchor, 0, cast_dir_left_x, cast_dir_left_z, &ninfo);
```
1. **Token ID as Coordinate**: The integer Token ID (e.g. `12053` or `32000`) is passed directly as the `ray_origin_x` coordinate.
2. **Out of Grid Bounds**: The model's coordinate grid is scaled to `grid_scale` (typically `1000`), meaning node coordinates are between `0` and `1000`. Passing a token ID like `12053` puts the ray origin completely outside the model's coordinate space.
3. **Loss of Semantic Proximity**: Vocabulary indexes have no spatial or semantic proximity in GGUF tokenizers (e.g., token ID `12` and `13` might be semantically unrelated, while token ID `12` and `15000` could be synonyms). Treating the token index as a spatial coordinate destroys the ontological alignment.

---

## 2. Selected Architectural Solution: Option A (Coordinate Lookup via Token Embeddings)

We have decided to proceed with **Option A** (Coordinate Lookup via Token Embeddings). 

During inference:
1. When a Token ID $T$ is passed as an anchor, the engine will query the coordinate $(x,y,z)$ of the Core Knowledge Node representing the embedding vector for token $T$.
2. This coordinate will serve as the origin of the ray cast.
3. This ensures that the ray casting matches the semantic space of the model's trained parameters.


---

## 3. Recommended Design Choice

We recommend **Option A** (Coordinate Lookup via Token Embeddings) as it guarantees that token relationships and proximity correspond exactly to the model's learned weights.
