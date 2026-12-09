# MOE FOR ALL

[![Release](https://img.shields.io/github/v/release/PRIYAGDEV/moe-for-all?style=flat-square&color=blue)](https://github.com/PRIYAGDEV/moe-for-all/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)
[![Pure Rust](https://img.shields.io/badge/Built%20with-Pure%20Rust-orange.svg?style=flat-square)](https://www.rust-lang.org/)
[![Platform](https://img.shields.io/badge/Windows%20x64-CPU%20%2B%20CUDA%2012.8-0078D6?style=flat-square)](https://github.com/PRIYAGDEV/moe-for-all/releases/latest)

**Pure-Rust native desktop LLM studio & MoE inference engine for running massive Mixture-of-Experts models (like Qwen4-35B-A3B) and standard GGUFs (Llama, Qwen2/3, Mistral, Gemma2, Phi3) on everyday consumer GPUs (6 GB VRAM, 16 GB RAM).**

---

## Quick Download & Install (No Build Required)

Download the prebuilt Windows x64 portable archive from [**GitHub Releases**](https://github.com/PRIYAGDEV/moe-for-all/releases/latest):

1. **Download** `MOE-FOR-ALL-v*-win-x64-cpu.zip` from the [latest release](https://github.com/PRIYAGDEV/moe-for-all/releases/latest).
2. **Extract** the zip to any folder.
3. **Run** either:
   - Double-click **`moe-for-all.exe`** immediately for portable use, **or**
   - Run **`.\install-windows.ps1`** in PowerShell to install to `%LOCALAPPDATA%\Programs\MoEForAll`, create **Start Menu** & **Desktop** shortcuts, and automatically copy CUDA 12.8 runtime DLLs if CUDA Toolkit is installed.

> **Note for NVIDIA CUDA builds:** The prebuilt zip is CPU-portable (~20 MB, zero external DLL dependencies) and also supports **Hybrid Turbo** (`llama.cpp` CUDA backend) downloadable directly inside the in-app **Model Hub**. To enable native Candle CUDA 12.8 inside the Pure-Rust engine, see [Build from Source (CUDA 12.8)](#cuda-128-build-rtx-3050--nvidia-gpu).

---

## Features & Architecture

- **Built-in Pure-Rust Inference Engine (`qwen4-engine`):**
  - Full 40-layer **Qwen4 (`qwen4exp`)** forward pass: 30 Gated DeltaNet (GDN) layers, 10 QSA sparse-attention layers + indexer, `blk.1` PLE n-gram hash + dilated conv1d, 4-stream Hyper-Connections, 256-expert MoE + shared expert, and `blk.40` MTP speculative draft head.
  - Universal dense GGUF runner supporting **Llama, Qwen2, Qwen3, Mistral, Gemma2, and Phi3**.
  - Hand-tuned **AVX2/FMA** kernels for `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q6_K`, `Q8_0` alongside **Candle CUDA** (`0.11.1`) `Q4_K` `indexed_moe_forward` and static VRAM caching.
- **Hybrid Turbo Auto-Tuner (`llama.cpp`):** Probes GPU VRAM, host RAM, and CPU SIMD, then automatically configures `--cpu-moe`, `-ot per_layer_token_embd=CPU`, flash attention, and optimal GPU/CPU layer split so 25–35B+ models never OOM on 6 GB cards.
- **Hugging Face Model Hub & Resumable Downloader:** Live Hugging Face GGUF search, recursive quant inspection, **Hardware Fit Badges** tailored to your GPU/RAM, and a resumable multi-shard GGUF downloader (plus one-click `llama.cpp` Windows binary fetch with SHA-256 verification).
- **OLED Dark Studio UI (`strata-app`):**
  - **Model-Aware Reasoning Controls:** Automatic capability detection (`Off` / `Low` / `Medium` / `High` effort) for thinking/reasoning models.
  - **HTML 3D Preview:** Instant one-click browser preview for generated HTML / Three.js / interactive 3D pages.
- **Local API Server (`127.0.0.1:11435`):** Built-in pure-Rust HTTP/1.1 server with per-session bearer auth & localhost CORS, compatible with:
  - **Claude Code:** Anthropic Messages API (`POST /v1/messages`)
  - **Cline / Kilo Code / OpenCode:** OpenAI-compatible endpoints (`GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`)
  - **Ollama clients:** Ollama-compatible endpoints (`GET /api/tags`, `POST /api/chat`, `POST /api/generate`)

### Workspace Layout

```text
crates/
  qwen4-core/     # Config, GGUF metadata reader, MoE router, LRU cache, transition predictor
  qwen4-engine/   # Pure-Rust inference engine (Qwen4 GDN/QSA/PLE/MoE/MTP, dense GGUFs, CUDA/AVX2)
  qwen4-bench/    # CLI inspection, trace profiling, MTP & server benchmarking harness
  strata-app/     # Native eframe/egui desktop studio + local API server + Model Hub
docs/
  qwen4exp-spec.md
```

---

## Real Hardware Benchmarks

Measured on **Intel i5-14400F · NVIDIA RTX 3050 6 GB · 16 GB RAM** with `Qwen4-35B-A3B-UD-IQ3_XXS` (`28.7 GB` split GGUF, `11.5 GB` `IQ4_NL` PLE table in RAM/mmap):

| Mode / Configuration | Decode Speed | Notes |
|---|---|---|
| **Hybrid Turbo (`llama.cpp` CUDA auto-tuned, 16K ctx)** | **21.8 tok/s peak / 20.0 tok/s avg** | Attention/shared layers in VRAM, cold MoE + PLE in RAM |
| **Pure-Rust Engine (Warm CPU + MTP)** | **6.35 tok/s** | `blk.40` MTP speculative decoding (**89–90% acceptance**) |
| **Pure-Rust Engine (CUDA + 16 hot VRAM slots)** | **4.74 tok/s** | Static GPU cache + `candle-core` CUDA `indexed_moe_forward` |

---

## Build from Source (Windows CPU & CUDA 12.8)

### Prerequisites
- [Rust](https://rustup.rs/) (`stable-x86_64-pc-windows-msvc`)
- **For CUDA builds:** Visual Studio 2022 Build Tools (`VCTools` + Windows 11 SDK) and [NVIDIA CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-downloads)

### CPU Build & Run
```powershell
git clone https://github.com/PRIYAGDEV/moe-for-all.git
cd moe-for-all

# Run workspace tests
cargo test --workspace

# Build release binaries
cargo build --release -p strata-app -p qwen4-bench

# Launch the MOE FOR ALL desktop studio
cargo run --release -p strata-app

# Or install Start Menu & Desktop shortcuts
.\install-windows.ps1
```

### CUDA 12.8 Build (RTX 3050 / NVIDIA GPU)
```powershell
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
$env:PATH = "$env:CUDA_PATH\bin;C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64;$env:PATH"

# Run workspace + CUDA tests
cargo test --workspace --features cuda

# Build & launch MOE FOR ALL with native CUDA acceleration
cargo build --release -p strata-app -p qwen4-bench --features cuda
.\install-windows.ps1
```

### CLI Inspection (`qwen4-bench`)
```powershell
cargo run --release -p qwen4-bench -- inspect "C:\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
```

---

## License

Licensed under the [MIT License](LICENSE). Copyright (c) 2026 PRIYAGDEV.
