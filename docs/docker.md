# Running OLLASM with Docker

This guide explains how to package and run OLLASM (including the API server, CLI, and dashboard) inside isolated Docker containers.

---

## 1. Multi-Stage Dockerfile

We provide a multi-stage Dockerfile to keep the final runtime image lightweight while including the compilers and SDKs required for C, Rust, Go, and Vulkan.

Create a `Dockerfile` at the root of your project:

```dockerfile
# --- Build Stage ---
FROM ubuntu:22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

# Install core build dependencies, Go, and Vulkan SDK
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    curl \
    git \
    libvulkan-dev \
    vulkan-tools \
    golang-go \
    && rm -rf /var/lib/apt/lists/*

# Install Rust toolchain
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /app
COPY . .

# Compile C core
RUN cd ollasm-core/src/core && make clean && make release

# Compile Rust orchestrator
RUN cd ollasm-core/src/orchestrator && cargo build --release

# --- Runtime Stage ---
FROM ubuntu:22.04

# Install Vulkan runtime libraries and Python for dashboard
RUN apt-get update && apt-get install -y \
    libvulkan1 \
    vulkan-tools \
    python3 \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy binaries and model files from builder
COPY --from=builder /app/ollasm-core/src/orchestrator/target/release/ollasm /app/ollasm
COPY --from=builder /app/dashboard.py /app/dashboard.py
COPY --from=builder /app/model.qicf /app/model.qicf

EXPOSE 8080

CMD ["./ollasm", "server", "--model", "model.qicf", "--port", "8080"]
```

---

## 2. Build the Docker Image

Build the Docker image from the root of the repository:

```bash
docker build -t ollasm:latest .
```

---

## 3. Run the Container

### A. Run on CPU
```bash
docker run -d -p 8080:8080 --name ollasm-container ollasm:latest
```

### B. Run with GPU Hardware Acceleration (Vulkan)
To pass Vulkan GPU access from the host system into the container, map the device nodes `/dev/dri`:

```bash
docker run -d \
  -p 8080:8080 \
  --device /dev/dri:/dev/dri \
  --name ollasm-gpu-container \
  ollasm:latest
```

---

## 4. Monitor logs
You can monitor the output logs from the container using:
```bash
docker logs -f ollasm-container
```

> [!TIP]
> On NVIDIA GPUs, make sure the `nvidia-container-toolkit` is configured on the host machine to enable Vulkan compute acceleration inside the container environment.
