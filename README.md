# MOE FOR ALL

**Pure-Rust native desktop app & MoE inference engine for running massive Mixture-of-Experts models (like Qwen4-35B-A3B) and standard GGUFs (Llama, Qwen2/3, Mistral, Gemma2, Phi3) on everyday consumer GPUs (6 GB VRAM, 16 GB RAM).**

---

## Features

- **Auto-Hardware Detection & Optimal VRAM/RAM Split:** Probes GPU VRAM, host RAM, CPU SIMD capabilities (AVX2/FMA), and automatically computes layer/MoE/PLE offload placement so 25–35B+ models never OOM on 6 GB cards.
- **Built-in Pure-Rust Inference Engine (`qwen4-engine`):**
  - Full 40-layer **Qwen4 (`qwen4exp`)** forward pass: 30 Gated DeltaNet layers, 10 QSA sparse-attention layers + indexer, `blk.1` PLE n-gram hash + dilated conv1d, 4-stream Hyper-Connections, 256-expert MoE + shared expert, and `blk.40` MTP speculative draft head.
  - Hand-tuned **AVX2/FMA** kernels for `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q6_K`, `Q8_0` alongside **Candle CUDA** (`0.11.1`) `Q4_K` `indexed_moe_forward` and static VRAM caching.
  - Universal dense GGUF runner supporting **Llama, Qwen2/Qwen3, Mistral, Gemma2, and Phi3**.
- **Hybrid Turbo (`llama.cpp`) Auto-Tuner:** Automatically configures `--cpu-moe`, `-ot per_layer_token_embd=CPU`, flash attention, and optimal GPU/CPU split when a `llama-server.exe` backend is attached.
- **Local OpenAI & Ollama API Server (`127.0.0.1:11435`):** Built-in local server exposing OpenAI-compatible (`/v1/*`) and Ollama-compatible (`/api/*`) endpoints.
- **Built-in Model Hub:** Hardware Fit Badges for local GPU/RAM specs plus a resumable multi-shard GGUF downloader.

---

## Measured Benchmarks (Intel i5-14400F · RTX 3050 6 GB · 16 GB RAM)

Model: `Qwen4-35B-A3B-UD-IQ3_XXS` (`28.7 GB` split GGUF, `11.5 GB` `IQ4_NL` PLE table in RAM/mmap)

| Mode / Configuration | Decode Speed | Notes |
|---|---|---|
| **Hybrid Turbo (`llama.cpp` CUDA auto-tuned, 16K ctx)** | **21.8 tok/s peak / 20.0 tok/s avg** | Attention/shared layers in VRAM, cold MoE + PLE in RAM |
| **Pure-Rust Engine (Warm CPU + MTP)** | **6.35 tok/s** | `blk.40` MTP speculative decoding (**89–90% acceptance**) |
| **Pure-Rust Engine (CUDA + 16 hot VRAM slots)** | **4.74 tok/s** | Static GPU cache + `candle-core` CUDA `indexed_moe_forward` |

---

## Workspace Layout

```text
crates/
  qwen4-core/     # Config, GGUF metadata reader, MoE router, LRU cache, transition predictor
  qwen4-engine/   # Pure-Rust inference engine (Qwen4 GDN/QSA/PLE/MoE/MTP, dense GGUFs, CUDA/AVX2)
  qwen4-bench/    # CLI inspection, trace profiling, MTP & server benchmarking harness
  strata-app/     # Native eframe/egui desktop studio + local OpenAI/Ollama API + Model Hub
docs/
  qwen4exp-spec.md
```

---

## Quickstart (Windows)

### Prerequisites
- [Rust](https://rustup.rs/) (`stable-x86_64-pc-windows-msvc`)
- **For CUDA builds:** Visual Studio 2022 Build Tools (`VCTools` + Windows 11 SDK) and NVIDIA CUDA Toolkit `12.8`

### CPU Build & Run
```powershell
# Run workspace tests
cargo test --workspace

# Launch the MOE FOR ALL desktop studio
cargo run --release -p strata-app

# Inspect a GGUF file
cargo run --release -p qwen4-bench -- inspect "C:\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
```

### CUDA Build & Run (RTX 3050 / NVIDIA GPU)
```powershell
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
$env:PATH = "$env:CUDA_PATH\bin;C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64;$env:PATH"

# Run workspace + CUDA tests
cargo test --workspace --features cuda

# Launch MOE FOR ALL desktop studio with CUDA acceleration
cargo run --release -p strata-app --features cuda

# Build the CLI benchmark & inspection tool with CUDA
cargo build --release -p qwen4-bench --features cuda
```
