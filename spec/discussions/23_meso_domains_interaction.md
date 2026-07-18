# QICF Spec Part 23: Meso-Level Three-Domain Interaction & Routing Gaps

This document analyzes the architectural gaps, representation constraints, and interface challenges introduced by dividing the Meso-level Knowledge Blocks into three distinct functional domains: **Linguistic/Textual**, **Cognitive/Knowledge**, and **Emotional/Synthesis**.

---

## 1. Binary Layout Representation & Domain Identification
To support three distinct domains at the Meso level (Knowledge Blocks) without incurring heavy CPU/GPU scanning overhead, we have confirmed the design decision:

* **Tag-Based Domain Identification (Selected)**: Rather than using an explicit enum field that would require the CPU or GPU to scan and filter block headers repeatedly, the domain is specified directly via tag namespaces at the Meso level (e.g., `linguistic:`, `cognitive:`, `emotional:`). This groups entire blocks under a unified domain label.
* **Micro-Level Node Tags**: The individual Core Knowledge Nodes (Micro Level) nested within these blocks will still maintain their own specific local tags. This allows the runtime to parse, extract, and manipulate specific micro-units individually.

---

## 2. Vulkan Ray-Traced Cross-Domain Routing
The Vulkan backend routes activations by casting rays into 3D BVH structures. Dividing the model into three domains raises questions about spatial isolation and routing.

### Open Questions:
* **Spatial Coexistence**: Are the three domains located in the same 3D coordinate space $(x, y, z)$, or are they mathematically isolated?
  * *Single Coordinate Space*: Linguistic, Cognitive, and Emotional clusters coexist. A ray cast from a Linguistic anchor could physically intersect an Emotional AABB if they overlap in the grid.
  * *Dimensional/Layer Isolation*: Domains are separated by a dedicated axis (e.g., $z$-axis offset ranges) or exist in entirely separate BVH structures (requiring multiple ray dispatches).
* **Cross-Domain Activation**: How does an activation ray transition from a syntactic anchor (Linguistic) to select relevant facts (Cognitive) and apply tone (Emotional)? Does it require sequential dispatches, or can a single ray traverse multi-domain intersections?

---

## 3. Interaction Mechanics during Sandwich Generation
The bidirectional sandwich synthesis loop (DNA/RNA-like replication) must merge constraints from all three domains to compute final token logits.

### Open Questions:
* **Integration Function**: How are the activated nodes from the three domains mathematically blended?
  * *Linear Combination*: The weights/activations are combined using scalar coefficients:
    $$W_{final} = \alpha W_{linguistic} + \beta W_{cognitive} + \gamma W_{emotional}$$
  * *Sequential Filtering*: The Cognitive domain determines the core conceptual candidates, the Linguistic domain acts as a syntactic mask (filtering valid vocabulary), and the Emotional domain applies logit biases to adjust the stylistic expression.
  * *Tensor Product / Attention*: A multi-head cross-attention mechanism projects the three domain states into a shared space.

---

## 4. Tag Format and Query Optimization
Tags identify Knowledge Blocks and Core Knowledge Nodes, but strings are expensive to compare on GPU registers.

### Open Questions:
* **GPU-Friendly Tags**: How are Meso-level tags processed in Vulkan compute shaders?
  * If tags are stored as variable-length strings, GPU ray-queries will suffer from excessive branching and memory overhead.
  * *Proposed Solution*: Pre-hash tags into 64-bit integers (e.g., MurmurHash3 or FNV-1a) during GGUF conversion, allowing Vulkan shaders to perform fast integer comparisons instead of string matching.
