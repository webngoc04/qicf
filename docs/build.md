# OLLASM Source Build Guide

This document provides detailed instructions for building the **OLLASM** project on various platforms. The project consists of multiple components written in C, Rust, Go, Assembly, and GLSL.

---

## 1. System Requirements

To build the complete OLLASM project (C core, Rust orchestrator, and Go plugins), your system needs the following tools:

| Component | Required Version | Role |
| :--- | :--- | :--- |
| **GCC / Clang** | C99 support | Compiles the core C library (`src/core`) |
| **Rust Toolchain** | 1.70.0 or later | Compiles the orchestrator (`src/orchestrator`) |
| **Go Compiler** | 1.20 or later | Compiles the consensus & MCP verifier plugins (`src/plugins`) |
| **Vulkan SDK** | 1.3 or later | Enables GPU compute and Ray-Query support |
| **GNU Make / CMake**| 3.10 or later | Build system for the core C library |

---

## 2. Compilation for CPU Architectures (Assembly Kernels)

OLLASM integrates hand-written Assembly kernels for direct CPU register optimization. The optimization flags are as follows:

### A. Intel/AMD (x86_64)
- **AVX2 / AVX-512**: Optimizes vector math and quantized tensor operations.
- **AMX (Advanced Matrix Extensions)**: Enables hardware acceleration on modern Intel Xeon processors.
- Build command:
  ```bash
  make CFLAGS="-mavx512f -mamx-tile"
  ```

### B. ARM64 (aarch64)
- **NEON**: Automatically enabled on Apple Silicon and most ARM64 CPUs.
- **SVE (Scalable Vector Extension)**: Supported on high-performance ARM servers.
  ```bash
  make CFLAGS="-march=armv8-a+sve"
  ```

### C. RISC-V
- **RVV (RISC-V Vector extension)**: Enables vector operations on modern RISC-V hardware.
  ```bash
  make CFLAGS="-march=rv64gcv"
  ```

---

## 3. GPU Configuration (Vulkan Compute & Ray-Query)

OLLASM leverages **Vulkan** as a cross-platform GPU compute backend, using hardware Ray-Query features for 3D node activations.

### Setting Up the Vulkan SDK
- **Ubuntu/Debian**:
  ```bash
  sudo apt-get install vulkan-sdk
  ```
- **Windows**: Download the installer from the LunarG Vulkan SDK page.
- **macOS**: MoltenVK is used to map Vulkan APIs to Apple Metal.

Build command with Vulkan support:
```bash
make OLLASM_VULKAN=1
```

---

## 4. Step-by-Step Build Process

The project is structured as a monorepo. Components must be built in order:

### Step 1: Compile the C Core (`src/core`)
The C core manages the QICF format, quantization, and tensor mathematics:
```bash
cd ollasm-core/src/core
make clean && make release
```
This builds `libollasm_core.a` and creates test executables `test_inspect` and `test_load`.

### Step 2: Compile the Go Plugins (`src/plugins`)
Compile the verifier and MCP plugin engine:
```bash
cd ../plugins
go build -buildmode=c-shared -o libollasm_plugins.so verifier.go
```

### Step 3: Build the Rust Orchestrator (`src/orchestrator`)
The Rust orchestrator serves as the CLI, HTTP API server, and gRPC interface:
```bash
cd ../orchestrator
cargo build --release
```
*Note*: Rust's `build.rs` script automatically links the C library (`libollasm_core.a`) built in Step 1.

---

## 5. Troubleshooting Common Build Errors

### Error 1: `vulkan/vulkan.h: No such file or directory`
- **Cause**: Vulkan SDK is not installed or the environment variables are not configured.
- **Solution**: 
  - Ensure the `VULKAN_SDK` environment variable points to your Vulkan installation directory.
  - On Linux, source `/etc/profile.d/vulkan_sdk.sh` or install the `libvulkan-dev` package.

### Error 2: FFI Linkage Error (`undefined reference to olm_*`)
- **Cause**: The core C library has not been built before running Cargo.
- **Solution**: Navigate to `src/core` and run `make` first, then run `cargo build`.
