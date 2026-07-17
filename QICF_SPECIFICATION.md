# QICF Specification Directory

To make it easier for AI developers to process and build the project step-by-step, the QICF specification has been split into modular files:

1. **[Part 1: Overview & Architecture](spec/01_overview.md)**: High-level vision, tech stack roles, and folder structures.
2. **[Part 2: File Format & Layout](spec/02_format_layout.md)**: Binary magic bytes, fixed header schema, B-Tree index, and 3D coordinate-based dynamic quantization.
3. **[Part 3: Execution & Vulkan Ray-Tracing](spec/03_execution_vulkan.md)**: Memory-mapping pipeline, 2D-to-3D projection, and hardware ray-query (Vulkan RT) node activations.
4. **[Part 4: CoW & Live-Training](spec/04_cow_training.md)**: Dynamic live-tuning, node-level checksums, and BTRFS-inspired Copy-on-Write rollback structures.
5. **[Part 5: Go Plugins & Verification Engine](spec/05_plugins.md)**: Model Context Protocol (MCP) plugins, multi-source consensus cross-verification, and semantic distillation.
6. **[Part 6: User & Developer Interfaces](spec/06_interfaces.md)**: Rust orchestrator CLI command structures, gRPC, and OpenAI-compatible REST API.
7. **[Part 7: Design Decisions & Implementation Guidelines](spec/07_design_decisions.md)**: Confirmed design decisions for Vulkan fallback, 2D-to-3D projection, Go plugin consensus, bidirectional synthesis, and VRAM management.
