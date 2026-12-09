# `qwen4exp` (`Qwen4-35B-A3B`) Engineering Specification

Reference derived from `EricLBuehler/mistral.rs` (`master`: `mistralrs-core/src/gguf/qwen4exp.rs`, `src/vision_models/qwen4_exp/{text,ple,qsa,config,mtp}.rs`, `src/gdn/{layer,backend,norm}.rs`, `src/layers/{hyper_connection,gated_add,rotary}.rs`, `src/gguf/qwen_multimodal_bindings.rs`) cross-checked against `C:\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ3_XXS-0000{1,2}-of-00002.gguf`.

---

## 1. Concrete `Qwen4-35B-A3B` Dimensions & Schedule

| Parameter | GGUF Metadata Key (`qwen4exp.*`) | Value |
|---|---|---|
| Architecture | `general.architecture` | `qwen4exp` |
| Main decoder layers | `block_count` (`41` incl. `blk.40` MTP) | `40` (`blk.0..blk.39`) |
| MTP layers | `nextn_predict_layers` | `1` (`blk.40`) |
| Hidden size ($H$) | `embedding_length` | `2048` |
| Vocab size ($V$) | `token_embd.weight` rows | `248320` |
| Context length | `context_length` | `1048576` |
| RMSNorm eps ($\epsilon$) | `attention.layer_norm_rms_epsilon` | `1e-6` |
| Hyper-connection streams ($S_{hc}$) | `hyper_connection.count` | `4` (`S_hc * H = 8192`) |
| Hyper-connection low rank ($R_{hc}$) | `hyper_connection.low_rank` | `256` |
| Full-attn interval | `full_attention_interval` | `4` |
| QSA layers (`compress_ratios[i] == 4`) | `attention.compress_ratios` | `3, 7, 11, 15, 19, 23, 27, 31, 35, 39` (10 layers) |
| GDN layers (`compress_ratios[i] == 0`) | `attention.recurrent_layers` | All other 30 layers in `0..40` |
| Attention heads ($N_q / N_{kv} / d_h$) | `attention.head_count` / `head_count_kv` / `key_length` | `16` / `2` / `256` |
| RoPE dims & base | `rope.dimension_count`, `dimension_sections`, `freq_base` | `64` (`0.25 * 256`), `[11, 11, 10]` interleaved MRoPE, `1e7` |
| QSA indexer | `attention.indexer.{head_count,key_length,top_k}` | `4` heads, `kv_heads=1`, `head_dim=128`, `top_k=2048`, `ratio=4` |
| GDN dims | `ssm.{group_count,time_step_rank,state_size,inner_size,conv_kernel}` | `16` k-heads, `32` v-heads, `k_dim=128`, `v_dim=128` (`4096/32`), `conv_kernel=4` |
| MoE dims | `expert_count`, `expert_used_count`, `expert_*_length` | `256` routed (`top_k=8`), `moe_inter=512`, `shared_inter=512` |
| PLE layer | `ple.layers`, `ple.{ngram_size,heads_per_ngram,conv_kernel,eos_token_id}`, `embedding_length_per_layer_input` | `[1]` (`blk.1`), `ngram=3`, `heads_per_ngram=8` (`16` heads), `head_dim=128`, `ple_embed_dim=2048`, `conv_kernel=4`, `eos=248044` |

---

## 2. Forward Pass & 4-Stream Hyper-Connections (`GatedResidual`)

### 2.1 End-to-End Layer Dataflow (`0..39`)
1. **Embedding & Stream Broadcast:**
   - $x_0 = \text{embed\_tokens}(\text{input\_ids}) \in \mathbb{R}^{B \times S \times 2048}$.
   - Repeat across 4 streams: $\text{res} = \text{repeat}(x_0, (1, 1, 4)) \in \mathbb{R}^{B \times S \times 8192}$.
2. **Per-Layer Loop ($i = 0 \dots 39$):**
   - **PLE Injection (only at $i = 1$):** $\text{res} \leftarrow \text{PLE}(\text{res}, \text{input\_ids})$.
   - **Token-Mixer Block (`attn_hc` wrapping QSA or GDN):**
     1. $x_n = \text{HC\_Norm}(\text{res}, \text{hc\_attn\_norm})$
     2. $(h, \text{inject}) = \text{HC\_MixAndInject}(x_n)$
     3. $\text{out} = \text{QSA}(h)$ if $(i+1) \bmod 4 = 0$ else $\text{GDN}(h)$ ($\in \mathbb{R}^{B \times S \times 2048}$)
     4. $\text{res} \leftarrow \text{HC\_Combine}(\text{res}, \text{out}, \text{inject})$
   - **FFN/MoE Block (`mlp_hc` wrapping `SparseMoeBlock`):**
     1. $x_n = \text{HC\_Norm}(\text{res}, \text{hc\_ffn\_norm})$
     2. $(h, \text{inject}) = \text{HC\_MixAndInject}(x_n)$
     3. $\text{out} = \text{SparseMoe}(h)$ ($\in \mathbb{R}^{B \times S \times 2048}$)
     4. $\text{res} \leftarrow \text{HC\_Combine}(\text{res}, \text{out}, \text{inject})$
3. **Final Output Head (`hyper_connection_mixer`, no `inject`):**
   - $x_n = \text{HC\_Norm}(\text{res}, \text{output\_hc\_norm})$
   - $x_s = \text{HC\_Mix}(x_n) \in \mathbb{R}^{B \times S \times 2048}$
   - $\text{logits} = x_s \, W_{\text{lm\_head}}^T$ (`output.weight`, untied).

### 2.2 `GatedResidual` Exact Equations (`hc = 4`, `hidden = 2048`, `rank = 256`)
- **GGUF Norm Weights (Already `+1`-Shifted on Disk!):** Unsloth / `llama.cpp` GGUF files **already store `1 + w_hf`** in all norm weights (verified directly in `Qwen4-35B-A3B-UD-IQ3_XXS`: e.g. `blk.0.hc_attn_norm.weight` mean `+0.909`, `output_hc_norm.weight` mean `+4.327`, `blk.1.ple_norm_key.weight` mean `+1.056`, `blk.3.attn_q_norm.weight` mean `+1.297`). *(Note: `mistral.rs` `qwen4exp.rs` subtracts `1.0` on load via `affine(1.0, -1.0)` only so its HF `GemmaRmsNorm`/`GatedResidual` can add `1.0` back.)* A native GGUF engine uses the GGUF norm tensor $w_{\text{gguf}}$ **directly without adding `+1.0`**.
- **`HC_Norm(res)` (`grouped_rms_norm`):** Reshape $\text{res}$ to $[B, S, 4, 2048]$ in F32, normalize each $2048$-wide stream independently, then multiply by $w_{\text{gguf}} \in \mathbb{R}^{8192}$:
  $$\text{normed}_{b,s,g,d} = \frac{\text{res}_{b,s,g,d}}{\sqrt{\frac{1}{2048}\sum_{j=0}^{2047} \text{res}_{b,s,g,j}^2 + \epsilon}} \cdot w_{\text{gguf}, g\cdot 2048 + d}$$
- **`HC_Mix(xn)`:**
  $$\text{lo} = \text{SiLU}\!\left(\frac{x_n \, W_{\text{down}}^T}{4}\right) \in \mathbb{R}^{B \times S \times 256}, \qquad \text{gate} = \sigma(\text{lo} \, W_{\text{up}}^T) \in \mathbb{R}^{B \times S \times 8192}$$
  $$h = \frac{1}{4}\sum_{g=0}^{3} (x_n \odot \text{gate})_{:,:,g,:} \in \mathbb{R}^{B \times S \times 2048} \quad (\text{mean in F32})$$
- **`HC_Inject(xn)`:** $\text{inject} = x_n \, W_{\text{inject}}^T \in \mathbb{R}^{B \times S \times 4}$. Note that GGUF merges `down` (`256` rows) and `inject` (`4` rows) into `hc_{attn,ffn}_down_inject.weight` (`[8192, 260]` in GGUF col-major = `[260, 8192]` row-major).
- **`HC_Combine(res, out, inject)`:**
  $$\alpha_g = 2 \cdot \sigma(\text{inject}_g / 4), \qquad \text{res}_{:,:,g,:} \leftarrow \text{res}_{:,:,g,:} + \alpha_g \cdot \text{out} \quad (\text{in F32})$$

---

## 3. PLE N-Gram Hash & `blk.1` Projection (`PleLayer`)

### 3.1 N-Gram Hash Formula (`ngram_size = 3`, `heads_per_ngram = 8`, `num_heads = 16`)
From `qwen4exp.ple.*` GGUF metadata:
- `layer_multipliers`: `[23703573157769, 20109073645365, 8052911324071]` (`u64` length `3`)
- `head_vocab_sizes`: 16 primes starting at `10000019` up to `10000339` (sum = `160_003_584` rows)
- `head_offsets`: cumulative prefix sums `[0, 10000019, 20000098, ..., 150002747]`
- `eos = 248044`

For token at local index `local` with prior sequence `history` (`context_len = ngram_size - 1 = 2`):
1. Build context window `ctx[0..3]`:
   - `ctx[0] = tokens[local]`
   - For `s` in `1, 2`: look back `s` tokens (`tokens[local - s]` or `history`). Maintain `cut = false`; if the prior token does not exist **or** equals `eos`, set `cut = true`. Whenever `cut == true`, set `ctx[s] = eos` (prevents n-grams crossing sequence/EOS boundaries).
2. Compute `16` table row indices (`n in 2..=3`, `g in 0..8`):
   $$\text{mixed}_n = \bigoplus_{j=0}^{n-1} \big(\text{ctx}[j] \cdot_{\text{wrap64}} \text{layer\_multipliers}[j]\big)$$
   $$h = (n - 2)\cdot 8 + g, \qquad \text{row}[h] = (\text{mixed}_n \bmod \text{head\_vocab\_sizes}[h]) + \text{head\_offsets}[h]$$
3. Gather `16` rows of width `128` from `per_layer_token_embd.weight` (`[128, 160003584]` in GGUF, `IQ4_NL` dtype `20`), concatenating into $\text{emb} \in \mathbb{R}^{N \times 2048}$ (`N` tokens).

### 3.2 `blk.1` Gate & Dilated Causal Conv1D (`kernel = 4`, `dilation = 3`, `state_len = 9`)
1. **Linear Projections:**
   - $\text{key} = \text{emb} \, W_{\text{ple\_key}}^T \in \mathbb{R}^{N \times 8192}$ (`blk.1.ple_key.weight`)
   - $\text{value} = \text{emb} \, W_{\text{ple\_value}}^T \in \mathbb{R}^{N \times 2048}$ (`blk.1.ple_value.weight`)
2. **Per-Stream Gating (F32):**
   - $K = \text{HC\_Norm}(\text{key}, \text{ple\_norm\_key}) \in \mathbb{R}^{N \times 4 \times 2048}$ (`w_gguf` used directly)
   - $Q = \text{HC\_Norm}(\text{res\_flat}, \text{ple\_norm\_query}) \in \mathbb{R}^{N \times 4 \times 2048}$ (`w_gguf` used directly)
   - $d = \frac{1}{\sqrt{2048}} \sum_{j=0}^{2047} K_{:,:,j} Q_{:,:,j} \in \mathbb{R}^{N \times 4 \times 1}$
   - $\text{gate} = \sigma\!\big(\text{sign}(d) \cdot \sqrt{\max(|d|, 10^{-6})}\big)$
   - $\text{gated} = \text{reshape}\big(\text{gate} \odot \text{value.unsqueeze}(1), [N, 8192]\big)$
3. **Conv Norm & Dilated Causal Depthwise Conv1D:**
   - $\text{normed} = \text{HC\_Norm}(\text{gated}, \text{ple\_norm\_conv}) \in \mathbb{R}^{N \times 8192}$ (`w_gguf` used directly)
   - Maintain per-sequence conv history buffer `state` of shape `[8192, state_len]` where `state_len = (4 - 1) * 3 = 9` (oldest-to-newest).
   - Concatenate `[history, normed]` along time (`[T_hist + len, 8192]`), convolve with taps spaced by `dilation = 3` (`offset = state_len - (kernel - 1 - k) * 3` for `k = 0..4`) against `blk.1.ple_conv1d.weight` (`[8192, 4]`), apply $\text{SiLU}(\text{acc})$, and keep the trailing `9` frames as the new `state`.
4. **Output:** $\text{res\_flat} \leftarrow \text{res\_flat} + \text{gated} + \text{conv\_out}$.

---

## 4. Gated DeltaNet Recurrent Step (30 Layers)

### 4.1 Projections & Causal Conv1D
- $N_k = 16$, $d_k = 128$ ($\text{key\_dim} = 2048$); $N_v = 32$, $d_v = 128$ ($\text{value\_dim} = 4096$); $\text{conv\_dim} = 2 \cdot 2048 + 4096 = 8192$.
- **Split merged projections:**
  - `blk.L.attn_qkv_gate.weight` (`[2048, 12288]` in GGUF) $\to$ `qkv` (`8192` rows) + `z` (`4096` rows).
  - `blk.L.ssm_beta_alpha.weight` (`[2048, 64]` in GGUF) $\to$ `b` (`32` rows) + `a` (`32` rows).
- **Depthwise Causal Conv1D (`kernel = 4`) + SiLU:**
  - Prepend `conv_state` (`[B, 8192, 4]`), convolve each channel with `blk.L.ssm_conv1d.weight` (`[8192, 4]`), apply **SiLU**, update `conv_state` to the last `4` pre-conv frames (`[mixed_qkv]`).

### 4.2 Head Expansion (`Tiled` Layout!) & Recurrence (F32)
- Split convolved `qkv` into $q \in \mathbb{R}^{B \times S \times 16 \times 128}$, $k \in \mathbb{R}^{B \times S \times 16 \times 128}$, $v \in \mathbb{R}^{B \times S \times 32 \times 128}$.
- **CRITICAL (`v_head_layout = Tiled`):** `qwen4exp.rs` sets `_mistralrs_gdn_v_head_layout = "tiled"`. Expand $q, k$ from $16 \to 32$ heads by **tiling** (`hk = hv % 16`), *not* contiguous grouping (`hv / 2`).
- L2-normalize $q$ and $k$ per head ($\epsilon = 10^{-6}$), and scale $q$ by $1 / \sqrt{128}$:
  $$\hat{k} = \frac{k}{\sqrt{\|k\|_2^2 + 10^{-6}}}, \qquad \hat{q} = \frac{1}{\sqrt{128}} \cdot \frac{q}{\sqrt{\|q\|_2^2 + 10^{-6}}}$$
- Gating scalars (F32):
  $$\beta_t = \sigma(b_t), \qquad g_t = -\exp(A_{\log}) \cdot \text{softplus}(a_t + \text{dt\_bias}) = \text{ssm\_a} \cdot \text{softplus}(a_t + \text{dt\_bias}), \qquad \gamma_t = \exp(g_t)$$
  *(Note: `qwen_multimodal_bindings.rs` computes $A_{\log} = \log(-\text{ssm\_a})$, so $-\exp(A_{\log}) = \text{ssm\_a}$ directly.)*
- **Recurrent update per `(batch, hv)`** on F32 state $S \in \mathbb{R}^{128 \times 128}$ (key-major $[d_k, d_v]$ or transposed value-major):
  1. $S \leftarrow \gamma_t \cdot S$
  2. $m = S^T \hat{k}_t \in \mathbb{R}^{128}$ (`kv_mem`)
  3. $\delta = (v_t - m) \cdot \beta_t \in \mathbb{R}^{128}$
  4. $S \leftarrow S + \hat{k}_t \otimes \delta$ (rank-1 update)
  5. $y_t = S^T \hat{q}_t \in \mathbb{R}^{128}$
- **Gated RMSNorm & Output Projection:**
  - **CRITICAL:** `ssm_norm.weight` (`[128]`) is **NOT** `+1`-shifted, and `qwen4exp` hardcodes **sigmoid** output gating (`OUTPUT_GATE_TYPE = "sigmoid"`):
    $$y_{\text{norm}} = \text{RMSNorm}(y, \text{ssm\_norm.weight}, \epsilon) \odot \sigma(z)$$
  - Reshape to `[B, S, 4096]` and project via `blk.L.ssm_out.weight` $\to \mathbb{R}^{B \times S \times 2048}$.

---

## 5. QSA Sparse Attention + Indexer (10 Layers: `3, 7, ..., 39`)

### 5.1 Main QKV + Output Gate + MRoPE
- `q_gate = x @ attn_q.weight` (`[B, S, 16, 512]`), split last dim into `q` (`256`) and `gate` (`256`).
- `k = x @ attn_k.weight` (`[B, S, 2, 256]`), `v = x @ attn_v.weight` (`[B, S, 2, 256]`), GQA `n_kv_groups = 8`.
- Apply RMSNorm (`attn_q_norm`, `attn_k_norm`, $\epsilon = 10^{-6}$, `w_gguf` direct) and interleaved 3-section MRoPE (`rot_dim = 64`, half-split, `rope_theta = 1e7`).
- Attention output $y \in \mathbb{R}^{B \times S \times 4096}$ is gated before output projection:
  $$\text{out} = \big(y \odot \sigma(\text{gate})\big) \, W_{\text{attn\_output}}^T \in \mathbb{R}^{B \times S \times 2048}$$

### 5.2 Block-Sparse Indexer (`n_heads = 4`, `head_dim = 128`, `ratio = 4`, `budget = 2048`, `topk = 512`)
1. Project `index_q = x @ indexer.q_proj` (`[B, S, 4, 128]`) and `raw_key = x @ indexer.k_proj` (`[B, S, 128]`); store `[raw_key | cos | sin]` (`128 + 32 + 32 = 192` floats) per KV token in aux cache.
2. **Indexer Query:** Apply `rms_norm(indexer.q_norm)` (`w_gguf` direct) + partial NeoX RoPE (`rot_dim = 64`, preserving input dtype rounding between norm and RoPE) $\to \hat{q}_{\text{idx}}$.
3. **Dense vs Sparse Switch:** If `max_kv_len <= budget + ratio - 1 = 2051`, run standard causal SDPA (`softmax_scale = 1 / sqrt(256)`).
4. **Block Keys & Selection (when `max_kv_len > 2051`):**
   - Partition complete prefix `0 .. nb*4` (`nb = (pos + 1) / 4`) into blocks of `4` tokens.
   - Mean-pool `raw_key` over each block of `4` tokens in F32; take `(cos, sin)` of the **first token** (`offset 0`) in each block; apply `rms_norm(indexer.k_norm)` (`w_gguf` direct) + partial NeoX RoPE $\to K_{\text{blk}} \in \mathbb{R}^{B \times n_{\text{blk}} \times 128}$.
   - Score each complete block:
     $$\text{score}_{b,i,\text{blk}} = \frac{1}{\sqrt{128}} \sum_{h=0}^{3} \text{ReLU}\!\big(\langle \hat{q}_{\text{idx}, b,i,h}, K_{\text{blk}, b,\text{blk}} \rangle\big)$$
   - Admit top-`512` (`budget / ratio`) complete blocks `[0..nb)` by `score` **plus** all tokens in the incomplete causal tail `[nb * 4 ..= pos]`. Mask out all other KV positions (`-inf`).

---

## 6. MoE Routing + Shared Expert (All 40 Layers)

Inside `SparseMoeBlock` (`xs` shape `[B, S, 2048]`, flattened `xs_flat` `[N, 2048]`):
1. **Routed Experts (`num_experts = 256`, `top_k = 8`, `moe_intermediate = 512`):**
   - `router_logits = xs_flat @ ffn_gate_inp.weight` (`[N, 256]`, F32).
   - `probs = softmax(router_logits, dim=-1)`.
   - Select top-`8` `(indices, weights)` per token and renormalize (`norm_topk_prob = true`): $w_k \leftarrow w_k / \sum_{j=0}^7 w_j$.
   - For each selected expert $e \in \text{topk}$:
     $$E_e(x) = \big(\text{SiLU}(x \, W_{\text{gate}, e}^T) \odot (x \, W_{\text{up}, e}^T)\big) \, W_{\text{down}, e}^T$$
   - $y_{\text{routed}} = \sum_{k=0}^{7} w_k \cdot E_{\text{idx}_k}(x)$.
2. **Shared Expert (`shared_intermediate = 512`):**
   - $y_{\text{shared}} = \big(\text{SiLU}(x \, W_{\text{gate\_shexp}}^T) \odot (x \, W_{\text{up\_shexp}}^T)\big) \, W_{\text{down\_shexp}}^T$.
   - $g_{\text{shared}} = \sigma(\text{xs\_flat} \, W_{\text{gate\_inp\_shexp}}^T) \in \mathbb{R}^{B \times S \times 1}$.
3. **Combine (`sigmoid_gated_add`):**
   $$\text{out} = y_{\text{routed}} + g_{\text{shared}} \odot y_{\text{shared}}$$

---

## 7. Complete GGUF Tensor Mapping & Quantization Dtypes (`UD-IQ3_XXS`)

Note: GGUF stores shapes in column-major order (`[in, out]`), which translates to row-major `[out, in]`. Observed GGML dtypes in `UD-IQ3_XXS`: `0=F32`, `1=F16`, `8=Q8_0`, `12=Q4_K`, `14=Q6_K`, `18=IQ3_XXS`, `20=IQ4_NL`, `21=IQ3_S`, `30=BF16`.

| GGUF Tensor Name | GGUF Shape | `UD-IQ3_XXS` Dtype | Notes / Native Role |
|---|---|---|---|
| `token_embd.weight` | `[2048, 248320]` | `IQ4_NL` (20) | `embed_tokens.weight` |
| `output.weight` | `[2048, 248320]` | `Q6_K` (14) | `lm_head.weight` (untied) |
| `per_layer_token_embd.weight` | `[128, 160003584]` | `IQ4_NL` (20) | **Shard 2** (`11.52 GB`); read raw on host/GPU |
| `output_hc_norm.weight` | `[8192]` | `F32` (0) | Final HC norm (`w_gguf` direct, already `1 + w_hf`) |
| `output_hc_down.weight` | `[8192, 256]` | `Q8_0` (8) | Final HC down proj |
| `output_hc_up.weight` | `[256, 8192]` | `Q8_0` (8) | Final HC up proj |
| `blk.{L}.hc_{attn,ffn}_norm.weight` | `[8192]` | `F32` (0) | HC norms (`L=0..39`, `w_gguf` direct) |
| `blk.{L}.hc_{attn,ffn}_down_inject.weight` | `[8192, 260]` | `Q8_0` (8) | Slice rows `0..256` (`down`), `256..260` (`inject`) |
| `blk.{L}.hc_{attn,ffn}_up.weight` | `[256, 8192]` | `Q8_0` (8) | HC up proj |
| `blk.{L}.ffn_gate_inp.weight` | `[2048, 256]` | `F32` (0) | MoE router (`mlp.gate`) |
| `blk.{L}.ffn_gate_exps.weight` | `[2048, 512, 256]` | `IQ3_XXS` (18) | Routed expert gate projections |
| `blk.{L}.ffn_up_exps.weight` | `[2048, 512, 256]` | `IQ3_XXS` (18) | Routed expert up projections |
| `blk.{L}.ffn_down_exps.weight` | `[512, 2048, 256]` | **`IQ3_S` (21)** | **Mixed quant!** Down experts use `IQ3_S` |
| `blk.{L}.ffn_gate_inp_shexp.weight` | `[2048]` | `F32` (0) | Shared expert gate (reshape `[1, 2048]`) |
| `blk.{L}.ffn_{gate,up,down}_shexp.weight` | `[2048, 512]` / `[512, 2048]` | `Q8_0` (8) | Shared expert MLP |
| `blk.{G}.attn_qkv_gate.weight` | `[2048, 12288]` | `Q6_K` (14) | GDN (`G` = 30 linear layers): `0..8192` `qkv`, `8192..12288` `z` |
| `blk.{G}.ssm_beta_alpha.weight` | `[2048, 64]` | `Q8_0` (8) | GDN: `0..32` `b`, `32..64` `a` |
| `blk.{G}.ssm_conv1d.weight` | `[4, 8192]` | `F32` (0) | GDN conv1d (reshape `[8192, 1, 4]`) |
| `blk.{G}.ssm_a`, `ssm_dt.bias` | `[32]` | `F32` (0) | `A_log = log(-ssm_a)` |
| `blk.{G}.ssm_norm.weight` | `[128]` | `F32` (0) | GDN norm (`RmsNormGated`) |
| `blk.{G}.ssm_out.weight` | `[4096, 2048]` | `Q8_0` (8) | GDN output proj |
| `blk.{Q}.attn_{q,k,v,output}.weight` | `[2048,8192/512]` / `[4096,2048]` | `Q8_0` (8) | QSA (`Q = 3,7,...,39`) |
| `blk.{Q}.attn_{q,k}_norm.weight` | `[256]` | `F32` (0) | Q/K norms (`w_gguf` direct) |
| `blk.{Q}.indexer.{q,k}_proj.weight` | `[2048, 512]` / `[2048, 128]` | `BF16` (30) | QSA indexer projections |
| `blk.{Q}.indexer.{q,k}_norm.weight` | `[128]` | `F32` (0) | Indexer norms (`w_gguf` direct) |
| `blk.1.ple_conv1d.weight` | `[4, 8192]` | `F16` (1) | PLE conv1d (reshape `[8192, 1, 4]`) |
| `blk.1.ple_key.weight` | `[2048, 8192]` | `BF16` (30) | PLE key proj |
| `blk.1.ple_value.weight` | `[2048, 2048]` | `BF16` (30) | PLE value proj |
| `blk.1.ple_norm_{key,query,conv}.weight` | `[8192]` | `F32` (0) | PLE norms (`w_gguf` direct) |
| `blk.40.*` & `blk.40.nextn.*` | QSA + MoE + `nextn.*` (30 tensors) | `Q4_K`/`BF16`/`F32` | MTP layer (see Section 9) |

---

## 8. Implementation Gotchas for `qwen4-engine`
1. **Mixed IQ Dtypes:** `UD-IQ3_XXS` requires **three** IQ dequant/GEMV kernels: `IQ3_XXS` (`18`, `ffn_gate_exps`/`ffn_up_exps`), `IQ3_S` (`21`, `ffn_down_exps`), and `IQ4_NL` (`20`, `token_embd.weight` + `per_layer_token_embd.weight`), in addition to `Q6_K`, `Q8_0`, `Q4_K` (used in `blk.40`), `BF16`, `F16`, `F32`.
2. **GGUF Norm Weights Already Include `+1.0`:** `llama.cpp` GGUF conversion already adds `+1` to all Gemma-style norms (`hc_*_norm`, `output_hc_norm`, `attn_{q,k}_norm`, `indexer.{q,k}_norm`, `ple_norm_*`, `nextn.{enorm,hnorm,hc_head_norm}`). Apply `w_gguf` directly without adding `+1.0` (only `mistral.rs` subtracts `1.0` on load to satisfy its HF `GemmaRmsNorm` wrapper).
3. **GDN `Tiled` V-Head Layout:** `hv = 0..31` maps to `hk = hv % 16`, **not** `hv / 2`.
4. **PLE Boundary Reset & Dilation:** Crossing any `eos_token_id` (`248044`) or missing history cuts all older n-gram slots to `eos`; `ple_conv1d` uses `dilation = 3` (`state_len = 9`), unlike GDN's `dilation = 1` (`state_len = 4`).

---

## 9. MTP Draft Head (`blk.40` / `nextn_predict_layers = 1`)

Reference: `mistralrs-core/src/vision_models/qwen4_exp/{mtp,speculative}.rs`, `src/speculative/{builtin_mtp,hybrid_state}.rs`, and `ggml-org/llama.cpp` `conversion/qwen4exp.py` + `src/models/qwen4exp.cpp`.

### 9.1 Exact `blk.40.*` Tensor Inventory (30 Tensors, `[879]..[908]` in Shard 1)
All `blk.40` linear/MoE/HC projections are quantized as `Q4_K` (`12`), indexer projections as `BF16` (`30`), and all norms/routers as `F32` (`0`):

| Index | Tensor Name | GGUF Shape | Type | Role |
|---|---|---|---|---|
| 879 | `blk.40.attn_k.weight` | `[2048 x 512]` | `Q4_K` (12) | QSA K proj |
| 880 | `blk.40.attn_k_norm.weight` | `[256]` | `F32` (0) | QSA K norm |
| 881 | `blk.40.attn_output.weight` | `[4096 x 2048]` | `Q4_K` (12) | QSA output proj |
| 882 | `blk.40.attn_q.weight` | `[2048 x 8192]` | `Q4_K` (12) | QSA Q+gate proj |
| 883 | `blk.40.attn_q_norm.weight` | `[256]` | `F32` (0) | QSA Q norm |
| 884 | `blk.40.attn_v.weight` | `[2048 x 512]` | `Q4_K` (12) | QSA V proj |
| 885 | `blk.40.ffn_down_exps.weight` | `[512 x 2048 x 256]` | `Q4_K` (12) | MoE down experts |
| 886 | `blk.40.ffn_down_shexp.weight` | `[512 x 2048]` | `Q4_K` (12) | Shared expert down |
| 887 | `blk.40.ffn_gate_exps.weight` | `[2048 x 512 x 256]` | `Q4_K` (12) | MoE gate experts |
| 888 | `blk.40.ffn_gate_inp.weight` | `[2048 x 256]` | `F32` (0) | MoE router |
| 889 | `blk.40.ffn_gate_inp_shexp.weight` | `[2048]` | `F32` (0) | Shared expert gate |
| 890 | `blk.40.ffn_gate_shexp.weight` | `[2048 x 512]` | `Q4_K` (12) | Shared expert gate proj |
| 891 | `blk.40.ffn_up_exps.weight` | `[2048 x 512 x 256]` | `Q4_K` (12) | MoE up experts |
| 892 | `blk.40.ffn_up_shexp.weight` | `[2048 x 512]` | `Q4_K` (12) | Shared expert up proj |
| 893 | `blk.40.hc_attn_down_inject.weight` | `[8192 x 260]` | `Q4_K` (12) | Attn HC down+inject |
| 894 | `blk.40.hc_attn_norm.weight` | `[8192]` | `F32` (0) | Attn HC norm |
| 895 | `blk.40.hc_attn_up.weight` | `[256 x 8192]` | `Q4_K` (12) | Attn HC up |
| 896 | `blk.40.hc_ffn_down_inject.weight` | `[8192 x 260]` | `Q4_K` (12) | FFN HC down+inject |
| 897 | `blk.40.hc_ffn_norm.weight` | `[8192]` | `F32` (0) | FFN HC norm |
| 898 | `blk.40.hc_ffn_up.weight` | `[256 x 8192]` | `Q4_K` (12) | FFN HC up |
| 899 | `blk.40.indexer.k_norm.weight` | `[128]` | `F32` (0) | Indexer K norm |
| 900 | `blk.40.indexer.k_proj.weight` | `[2048 x 128]` | `BF16` (30) | Indexer K proj |
| 901 | `blk.40.indexer.q_norm.weight` | `[128]` | `F32` (0) | Indexer Q norm |
| 902 | `blk.40.indexer.q_proj.weight` | `[2048 x 512]` | `BF16` (30) | Indexer Q proj |
| 903 | `blk.40.nextn.eh_proj.weight` | `[4096 x 2048]` | `Q4_K` (12) | `[fc_embedding ; fc_hidden]` (`[2048, 4096]` row-major) |
| 904 | `blk.40.nextn.enorm.weight` | `[2048]` | `F32` (0) | Norm on `embed(next_token)` |
| 905 | `blk.40.nextn.hc_head_down.weight` | `[8192 x 256]` | `Q4_K` (12) | Head HC down proj |
| 906 | `blk.40.nextn.hc_head_norm.weight` | `[8192]` | `F32` (0) | Head HC norm |
| 907 | `blk.40.nextn.hc_head_up.weight` | `[256 x 8192]` | `Q4_K` (12) | Head HC up proj |
| 908 | `blk.40.nextn.hnorm.weight` | `[8192]` | `F32` (0) | Norm on 4-stream `target_hidden` |

### 9.2 MTP Forward Pass
The MTP head **never reads PLE** and uses its own dedicated QSA KV cache slot (`kv_layer_idx = 40`, same `ratio = 4`, `budget = 2048` rules as layers `3,7,...,39`):

1. **Inputs at target position $p$:**
   - `input_embeds = token_embd(next_token)` $\in \mathbb{R}^{B \times R \times 2048}$ (shifted by +1: for prompt position $p$, fed token $p+1$; after target samples token $t$, fed $t$).
   - `target_hidden` $\in \mathbb{R}^{B \times R \times 8192}$: the **pre-`final_mixer` 4-stream residual** `res` captured right after layer 39's `mlp_hc.combine` (or the chained `chain_hidden` output from the previous draft step).
   - `positions` $\in \mathbb{Z}^{3 \times B \times R}$: MRoPE coordinates matching the target position (`p` on refresh, `p + 1` when chaining).
2. **Pre-FC Norms & `eh_proj` Fusion:**
   - $\tilde{e} = \text{RMSNorm}(\text{input\_embeds}, \text{nextn.enorm}, \epsilon) \in \mathbb{R}^{B \times R \times 2048}$, broadcast across 4 streams $\to \mathbb{R}^{B \times R \times 4 \times 2048}$.
   - $\tilde{h} = \text{RMSNorm}(\text{target\_hidden}, \text{nextn.hnorm}, \epsilon) \in \mathbb{R}^{B \times R \times 8192}$, reshaped to $\mathbb{R}^{B \times R \times 4 \times 2048}$.
   - Concatenate along the hidden axis to `[B, R, 4, 4096]` (`[e_norm ; h_norm_s]` for each stream $s \in 0..4$) and multiply by `blk.40.nextn.eh_proj.weight` (`[2048, 4096]` row-major; equivalent to `fc_embedding(e_norm) + fc_hidden(h_norm_s)`):
     $$\text{res}_{\text{mtp}} = \text{eh\_proj}\!\big([\tilde{e} \;;\; \tilde{h}_s]\big)_{s=0..3} \in \mathbb{R}^{B \times R \times 8192}$$
3. **Single QSA + MoE Layer (`blk.40`):**
   - `attn_hc` (`hc_attn_*`) $\to$ QSA Attention (`blk.40.attn_*` + `blk.40.indexer.*`, writing to MTP KV layer 40) $\to$ `hc_combine`.
   - `mlp_hc` (`hc_ffn_*`) $\to$ `SparseMoeBlock` (`blk.40.ffn_*` + `blk.40.ffn_gate_inp_shexp` / `shexp`) $\to$ `hc_combine`.
   - Save post-MoE 4-stream `res_mtp` as `chain_hidden` ($\in \mathbb{R}^{B \times R \times 8192}$) for multi-step drafting.
4. **Head Mixer & Draft Sampling:**
   - `xn = HC_Norm(res_mtp, nextn.hc_head_norm)`
   - `xs = HC_Mix(xn, nextn.hc_head_down, nextn.hc_head_up)` $\in \mathbb{R}^{B \times R \times 2048}$
   - `draft_logits = xs @ lm_head^T` (shared `output.weight`, `[2048, 248320]`).
   - Greedy draft token: $d_1 = \arg\max(\text{draft\_logits})$. For `n_predict > 1`, chain `(token = d_k, target_hidden = chain_hidden, position = pos + 1)`.

### 9.3 Greedy Speculative Verification & State Rollback Rules
For `n_predict = K` drafts $[d_1, \dots, d_K]$ following the last accepted token $t_0$ (at position $p_0$):
1. **Before Target Verify Forward (if $K \ge 1$, i.e. `seq_len = 1 + K > 1`):**
   - **GDN Stash (all 30 linear layers):** Snapshot pre-verify `(conv_state, recurrent_state)` for the batch slot, and during the target verify forward stash `(mixed_qkv, convolved_qkv, b, a)` across all `1 + K` tokens (or use CUDA checkpoint/transition lanes).
   - **PLE Stash (`blk.1`):** Snapshot pre-verify `conv_pool` (`[8192, 9]`) and `history_pool` (`[2]`), and stash `(conv_inputs [8192], token_ids)` for all `1 + K` tokens.
2. **Target Verify Forward:** Run target over `[t_0, d_1, \dots, d_K]` (`1 + K` tokens) in one pass, producing `target_logits[0..=K]` and `target_hidden[0..=K]`.
3. **Greedy Verification (`temperature = 0`):**
   - Let $y_j = \arg\max(\text{target\_logits}[j])$ for $j = 0 \dots K$.
   - Compare sequentially: accept $d_{j+1}$ while $y_j == d_{j+1}$.
   - At the first mismatch $y_j \ne d_{j+1}$, emit $y_j$ as the corrected token and reject $[d_{j+2}, \dots, d_K]$.
   - If all $K$ drafts match ($y_j == d_{j+1}$ for all $j < K$), emit $[d_1, \dots, d_K]$ **plus** the bonus token $y_K$ (`keep_rows = 1 + K`, `accepted_all = true`). Otherwise `keep_rows = 1 + j` (`accepted_all = false`, where `j` is the number of accepted drafts, and the newly corrected token $y_j$ becomes the next step's anchor $t_0$).
4. **State Commit / Rollback After Verification:**
   - **If `accepted_all == true` (`keep_rows = 1 + K`):** QSA KV caches, GDN states, and PLE state already reflect all `1 + K` verified tokens — commit directly with zero rollback.
   - **If `!accepted_all` (`keep_rows < 1 + K`):**
     - **QSA KV Cache (`3,7,...,39`) & MTP KV Cache (`40`):** Rewind `kv_len` to `base_len + keep_rows` (discarding KV/aux entries beyond `keep_rows`).
     - **GDN State (30 linear layers):** Restore the stashed pre-verify `(conv_state, recurrent_state)` and **replay** `causal_conv1d` + `gated_delta_rule_recurrence` over only `0..keep_rows` of the stashed `(mixed_qkv, b, a)` (or apply the transition log at `keep_rows`). *No projection matmuls need to be rerun.*
     - **PLE State (`blk.1`):** Concatenate stashed pre-verify `conv` (`[8192, 9]`) + `conv_inputs[0..keep_rows]` and keep the trailing `9` frames; concatenate stashed `history` (`[2]`) + `tokens[0..keep_rows]` and keep the trailing `2` token IDs.
   - **MTP Refresh:** On the next `propose`, refresh MTP (`kv_layer = 40`) over the newly accepted target rows `(toks[pos + 1], target_hidden[pos])` (plus any pending prompt tail at prefill boundary) so MTP's KV cache stays aligned before emitting the next draft.

