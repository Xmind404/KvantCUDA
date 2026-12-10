# KvantCUDA

```text
██   ██ ██    ██  █████  ███    ██ ████████  ██████ ██    ██ ██████   █████  
██  ██  ██    ██ ██   ██ ████   ██    ██    ██      ██    ██ ██   ██ ██   ██ 
█████   ██    ██ ███████ ██ ██  ██    ██    ██      ██    ██ ██   ██ ███████ 
██  ██   ██  ██  ██   ██ ██  ██ ██    ██    ██      ██    ██ ██   ██ ██   ██ 
██   ██   ████   ██   ██ ██   ████    ██     ██████  ██████  ██████  ██   ██ 
```

**KvantCUDA** (`kvant`) is an open-source, standalone LLM inference engine written from scratch in **C23** and **CUDA C++**, designed specifically for **software engineering workflows and AI coding agents** (such as Claude Code).

> Open-source project built by **Xmind404** and **AI (CODEX)**.

---

## Core Philosophy: Zero-VRAM Storage (RAM-Only Mode)

Most GPU inference engines lock model weights and KV caches inside VRAM. **KvantCUDA** inverts that model:

- **0.0 MB VRAM Storage:** Model weights, quantized KV caches, and runtime tensors live **exclusively in system RAM**.
- **GPU as a Pure Compute Accelerator:** The NVIDIA GPU operates directly against pinned/mapped host memory via CUDA Unified Virtual Addressing / Zero-Copy (`cudaHostRegisterMapped`) and `__shared__` memory micro-tiling to hide PCIe latency.
- **Low-RAM First:** Engineered for machines with 16–32 GB RAM using streaming memory-mapped I/O (`mmap` / OS virtual memory hints), active-only **MoE** expert routing, quantized KV caches (`Q8_0` / `Q4_0`), and aggressive GGUF quantizations (`Q4_K`, `IQ4_XS`, `Q3_K`, `Q2_K`, `FP4`).

---

## Planned Architecture & Capabilities

- **Modern C23 + CUDA C++ Core (`extern "C"`):** Pure C23 host engine (`nullptr`, `constexpr`, `[[nodiscard]]`, `#embed`) paired with custom CUDA kernels (RMSNorm, RoPE, SwiGLU, Softmax, Flash/Paged Attention over quantized RAM KV caches, and register-level on-the-fly dequantizing GEMV/GEMM). No Python, no heavy runtime frameworks.
- **Hardware Guardrails:** Pre-flight RAM and GPU verification that blocks startup if model + KV cache exceeds **85% of available free RAM**, detects missing CUDA drivers or unsupported GGUF architectures, and auto-computes `max_safe_ctx`.
- **Retro-Cyberpunk Terminal Dashboard:** Live ANSI HUD featuring `#embed` ASCII art, GPU/PCIe diagnostics, RAM bar, `VRAM STORAGE: 0.0 MB (RAM-ONLY MODE)` status, and real-time prefill/decode tok/s telemetry.
- **Anthropic / Claude Code Compatible HTTP+SSE Server:** Local C23 HTTP server (`POST /v1/messages`, `GET /v1/models`, `GET /health`) with full SSE streaming (`message_start`, `content_block_start`, `content_block_delta`, `message_delta`, `message_stop`) and structured `tool_use` parsing for coding tools (`Bash`, `Read`, `Edit`, `Write`, `Glob`, `Grep`).
- **Prefix Caching in RAM:** Reuses KV state across multi-turn agent sessions so system prompts and tool schemas are not recomputed every turn.

---

## Building & Testing with Frankenstein

KvantCUDA uses [**Frankenstein**](https://github.com/Xmind404) as its C/C++ project and build manager (`CMake` + `CTest` under the hood).

```bash
# Verify local compiler and build toolchain
frankenstein doctor

# Configure and compile
frankenstein build

# Run CTest suite
frankenstein test

# Run the binary
frankenstein run
```

---

## Project Status

- [x] Project initialized with Frankenstein (`C23`)
- [x] Repository hygiene (`.gitignore`) and open-source documentation (`README.md`)
- [ ] Core C23 platform, memory mapping & CUDA Zero-Copy runtime
- [ ] Hardware Guardrails (`free RAM <= 85%`, `max_safe_ctx`, GPU/CUDA audit)
- [ ] GGUF parser & quantization layouts (`Q4_K`, `IQ4_XS`, `Q3_K`, `Q2_K`, `FP4`)
- [ ] CUDA kernels (RMSNorm, RoPE, SwiGLU, Flash/Paged Attention, on-the-fly dequant GEMV/GEMM)
- [ ] KV Cache (`Q8_0` / `Q4_0`), Prefix Caching & MoE active-expert routing
- [ ] Terminal UI / Live Telemetry Dashboard (`#embed` ASCII logo)
- [ ] Local HTTP/SSE server (`/v1/messages`, `/v1/models`, `/health`) & `tool_use` parser

---

## Contributing

Contributions, benchmarks, and kernel optimizations are welcome! Feel free to open an issue or submit a pull request on GitHub.
