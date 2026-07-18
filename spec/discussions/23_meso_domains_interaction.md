# QICF Spec Part 23: Meso-Level Three-Domain Interaction & Routing Gaps

This document analyzes the architectural gaps, representation constraints, and interface challenges introduced by dividing the Meso-level Knowledge Blocks into three distinct functional domains: **Linguistic/Textual**, **Cognitive/Knowledge**, and **Emotional/Synthesis**.

---

## 1. Binary Layout Representation & Domain Identification
To support three distinct domains at the Meso level (Knowledge Blocks) without incurring heavy CPU/GPU scanning overhead, we have confirmed the design decision:

* **Tag-Based Domain Identification (Selected)**: Rather than using an explicit enum field that would require the CPU or GPU to scan and filter block headers repeatedly, the domain is specified directly via tag namespaces at the Meso level (e.g., `linguistic:`, `cognitive:`, `emotional:`). This groups entire blocks under a unified domain label.
* **Micro-Level Node Tags**: The individual Core Knowledge Nodes (Micro Level) nested within these blocks will still maintain their own specific local tags. This allows the runtime to parse, extract, and manipulate specific micro-units individually.

---

## 2. Vulkan Ray-Traced Cross-Domain Routing & Superposition
The Vulkan backend routes activations using a single unified BVH. We have confirmed the architectural design:

* **Shared Spatial Coexistence (Selected)**: The three domains (Linguistic, Cognitive, and Emotional) coexist within the same 3D coordinate space $(x, y, z)$ and are structured under a single unified Vulkan BVH. 
* **Quantum Superposition & Collapse Routing (Vector Giao Tiếp)**: Rather than executing sequential ray dispatches (e.g., routing cognitive facts, then linguistic syntax, then emotional tones step-by-step), routing is treated as a quantum superposition and collapse process:
  * The weights across all three domains exist in a superposition of potential activation states within the same coordinate grid.
  * Ray dispatches act as measurement operators. The overlapping vectors (communication vectors or "vector giao tiếp") cast from the context origins interact in the grid.
  * The intersection and closest points of approach of these rays trigger a "collapse" (sụp đổ) of the superposition state, selecting the active nodes that "glow" concurrently.
  * This single-dispatch design allows the GPU to resolve syntax, facts, and tone in parallel, avoiding execution overhead.

---

## 3. Interaction Mechanics & Pipelined GPU Execution
We have confirmed the execution model for integrating the three domains during token synthesis:

* **Pipelined Rolling Execution (Cuốn Chiếu Pipeline - Selected)**: Instead of using a static blending formula or a blocking sequential loop, the engine leverages the GPU's massive multi-threading capabilities to run a rolling, pipelined execution model:
  * **Cognitive-Driven Initiation**: The pipeline is initiated by the Cognitive (tri thức) block activation, which resolves the core factual/logical concepts first.
  * **Rolling Pipeline (Cuốn Chiếu)**: As soon as the Cognitive block outputs its intermediate representations, the subsequent domains (Linguistic/Textual and Emotional/Synthesis) begin processing these outputs in an overlapping, pipelined fashion. 
  * The Linguistic domain applies structural syntactic constraints, and the Emotional domain injects stylistic/tonal biases in parallel thread blocks, consuming data as soon as it is pushed from the prior stage.
  * This avoids synchronization barriers on the GPU, maximizing compute throughput and register reuse.

---

## 4. Tag Format & B-Tree Query Optimization
We have confirmed the design decision for tag resolution and query acceleration:

* **Hashed Tag Keys with B-Tree Integration (Selected)**: To eliminate the high overhead of string comparison on CPU registers and GPU threads:
  * Variable-length tags are pre-hashed into 64-bit unsigned integers (`uint64_t` keys using FNV-1a or MurmurHash3) during the GGUF-to-QICF compilation phase.
  * These `uint64_t` hash keys are applied directly as keys within the model's existing **B-Tree index structure**.
  * Lookups for blocks and nodes are resolved by searching the B-Tree using the integer hash keys, providing $O(\log N)$ search complexity with zero string comparison branching.
  * String representations of tags can still be preserved optionally in a separate non-critical metadata table for developer debugging and ontological inspection, keeping the active execution paths purely numeric.
