# QICF Spec Part 7: Design Decisions & Implementation Guidelines

This document outlines the confirmed design decisions and implementation guidelines resolved for the **ollasm** runtime. Use this specification as a blueprint for future AI-driven modifications and codebase enhancements.

---

## 1. Vulkan Ray-Query Hardware Fallback
*   **Context**: The runtime utilizes hardware-accelerated ray queries (`VK_KHR_ray_query`) to route activation rays through Bounding Volume Hierarchies (BVH) representing Knowledge Blocks. If the device does not support this extension (e.g., older or integrated GPUs), the system requires a software fallback.
*   **Decision**: 
    *   Implement a **software-defined BVH traversal** inside standard Vulkan Compute Shaders.
    *   If `qicf_vk_is_ray_query_supported` returns `false`, the pipeline must fallback to programmatically traversing the BVH structure (AABB ray-box intersections coded directly in GLSL) instead of failing or falling back fully to CPU.
*   **Implementation**:
    *   **Fallback Logic**: Handled in [qicf-vk.c](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-vk.c#L478) under [qicf_vk_is_ray_query_supported](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-vk.c#L478) and pipeline creation fallback routing.
    *   **Software Shader**: Traversal falls back to the software-defined GLSL BVH compute kernel at [bvh_traverse.comp](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/kernels/glsl/bvh_traverse.comp).

---

## 2. 2D-to-3D Model Projection & Condensation
*   **Context**: Converting flat weight tensors (e.g., GGUF) into the 3D-indexed QICF format.
*   **Decision**:
    *   Use a hybrid approach combining **weight-based projection** and **knowledge clustering**.
    *   An algorithm (e.g., K-means or Hierarchical Clustering) will analyze weight matrices and group related neurons/parameters into dense 3D coordinate clusters (Knowledge Blocks).
    *   Calculate Axis-Aligned Bounding Boxes (AABBs) around these clusters to serve as target boundaries for the Vulkan BVH.
*   **Implementation**:
    *   **Converter Subsystem**: Implemented in [qicf-converter.c](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-converter.c) which performs the GGUF-to-Knowledge block mapping and AABB calculation.
    *   **Format Layout**: Standardized in [qicf-format.c](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-format.c) and [ollasm-format.c](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/ollasm-format.c).

---

## 3. Go Plugin Consensus & Verification Sources
*   **Context**: Checking knowledge conflicts in [verifier.go](../ollasm-core/src/plugins/verifier.go) via external searches.
*   **Decision**:
    *   Implement a hybrid source model.
    *   **Default**: Keyless, free search endpoints (e.g., DuckDuckGo HTML scraping, Wikipedia API).
    *   **Configurable**: Support Google Custom Search API, Tavily API, or Brave Search API keys via environment variables.
    *   **Customization**: Allow developers to define a custom JSON configuration file mapping specific REST API endpoints to fetch domain-specific facts.
*   **Implementation**:
    *   **Consensus Verification**: Implemented in [verifier.go](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/plugins/verifier.go) and [distiller.go](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/plugins/distiller.go) using structured `OntologyDB` check against antonyms and synonyms to avoid logical conflicts.

---

## 4. DNA/RNA-like Bidirectional "Sandwich" Synthesis
*   **Context**: Iterative synthesis of middle tokens between context anchors.
*   **Decision**:
    *   Combine **Masked Iterative Filling** (Bidirectional Self-Attention mask) with **Dual-Ray Intersection in 3D Space**.
    *   Represent the Left Context and Right Context as two opposite rays cast into the 3D model grid.
    *   The intersection or point of closest approach between the two context rays determines which Knowledge Nodes "glow" and activate.
    *   These active nodes serve as templates to iteratively fill in masked middle tokens, maintaining semantic coherence from both anchors.
*   **Implementation**:
    *   **Embedding coordinate lookup & ray casting**: Implemented in [qicf-exec.c](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-exec.c#L390) (specifically `qicf_exec_sandwich_generate`) using coordinate lookup via token embeddings to project rays into 3D space.

---

## 5. Active VRAM Management & Vector-Based Pruning
*   **Context**: Evicting or compacting weights when GPU memory limits are reached.
*   **Decision**:
    *   Combine **Dynamic Attention-based Tracking** and **Cosine Similarity Thresholding**.
    *   The system monitors nodes at runtime, logging their activation frequency and magnitude.
    *   In parallel, evaluate the Cosine Similarity between the current prompt's activation vector and the coordinates of loaded Knowledge Blocks.
    *   Blocks with low activation frequency and low cosine similarity are selected first for memory eviction or compression into "High-Density Sleep" states.
*   **Implementation**:
    *   **Tracking and Compression**: Handled in [qicf-exec.c](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-exec.c) and memory eviction staging inside [qicf-vk.c](file:///home/furina/.openclaw/workspace/ollasm-core/ollasm-core/src/core/qicf-vk.c).
