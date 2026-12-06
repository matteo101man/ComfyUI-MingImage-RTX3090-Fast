# Architecture Guide (ASD-STE100)

This document explains how each optimization works, why it stays exact or near-exact, and why it stays safe on an RTX 3090.

---

## 1. RTX 3090 Hardware Roofline

An NVIDIA RTX 3090 (GA102, `sm_86`, 82 SMs, 24 GB GDDR6X) has two distinct Tensor Core throughput regimes:

- **BF16 × BF16 → FP32:** `256 FMA/clk/SM` (`71.16 TFLOPS` peak at `1,695 MHz`).
- **INT8 × INT8 → INT32:** `1,024 MAC/clk/SM` (`284.65 TOPS` peak, `4×` BF16 rate).

On Ming-Image-0.2-Design-Layer (`S = 14,368`, `H = 30`, `D = 128`), cuDNN BF16 SDPA already reaches `67.7 TFLOPS` (`95.1%` of BF16 peak). Because cuDNN is already near the hardware limit, pure kernel micro-tuning cannot double speed in BF16.

> **CAUTION:** Switching attention to INT8 Tensor Cores (`--use-ck-attention` or `comfy_kitchen.sol_attn`) drives all 82 SMs at full INT8 rate across linear projections and attention back-to-back. That pattern caused instant PSU Over-Current Protection resets (`Kernel-Power 41`, `BugcheckCode = 0`) on stock 350 W power delivery.

Because of this hardware limit, this project keeps **100% pure BF16 cuDNN SDPA** and gains speed by removing redundant computation.

---

## 2. Permanent Bit-Exact Lossless Optimizations

All six optimizations below preserve bit-exact output (`PSNR = inf`, `SSIM = 1.0`, `max_abs_diff = 0.0`). Set `MING_DISABLE_LOSSLESS_OPT=1` to turn them off.

### 2.1 Zero-VRAM Fused FFN (`w1 + w3 -> w13`)

- **File:** `comfy/supported_models.py` (`MingImage.process_unet_state_dict`) and `comfy/ldm/lumina/model.py` (`FeedForward`).
- **Mechanism:** At checkpoint load time, `w1` and `w3` concatenate along the output dimension into `w13` across all 34 FFN blocks (`w6a8_int8`, `int8_tensorwise`, `bf16`).
- **Result:** The model runs `27` ConvRot-256 activation rotations per forward pass instead of `54`, with zero extra VRAM.
- **Note:** Fused FP32 SwiGLU inside `w2` (`MING_FUSE_SWIGLU=1`) changes pixel values (`37.67 dB` PSNR) and stays disabled by default.

### 2.2 32-Expert Chunked FP32 MoE Dequantization

- **File:** `comfy/text_encoders/ming_image.py` (`BailingExperts.forward`).
- **Mechanism:** The Ling-Mini-2.0 text encoder has 256 MoE experts. Stock code dequantizes all 256 experts into a `3,072 MiB` FP32 tensor before routing. This patch loops over 8 chunks of 32 experts (`384 MiB` working buffer) and accumulates into the exact FP32 output.
- **Result:** Reclaims `2.65–2.92 GB` of peak VRAM in Stage 2 (`19.705 GB -> 16.782–17.050 GB`) and runs slightly faster due to better cache locality.

### 2.3 Native Causal SDPA Without Padding Mask

- **File:** `comfy/text_encoders/ming_image.py` (`BailingAttention`).
- **Mechanism:** When `attention_mask` contains no padding tokens, the encoder passes `is_causal=True, attn_mask=None` directly to PyTorch SDPA.
- **Result:** Uses the fast cuDNN causal flash kernel with zero mask tensor overhead.

### 2.4 Exact Cross-Step Static Context Caching

- **File:** `comfy/ldm/lumina/model.py` (`NextDiT._patchify_and_embed_lossless`).
- **Mechanism:** `cap_embedder`, `context_refiner`, `ref_frames` embeddings, and RoPE `freqs_cis` stay constant across all 12 Euler steps. The model caches them after an exact `torch.equal` check.
- **Result:** Cuts `context_refiner` executions from `24` to `2` per 12-step pass.

### 2.5 Exact CFG `noise_refiner` Deduplication

- **File:** `comfy/ldm/lumina/model.py` (`NextDiT._patchify_and_embed_lossless`).
- **Mechanism:** `noise_refiner` depends only on the noisy latent `x` and timestep `t`. Both `cond` and `uncond` passes share identical inputs at each step. The `cond` pass caches the output after a `torch.equal` check, and the `uncond` pass reuses and frees it immediately.
- **Result:** Cuts BF16 `noise_refiner` executions from `24` to `12` per 12-step pass.

### 2.6 Exact Final-Layer Dead-Token Pruning and In-Place Ops

- **File:** `comfy/ldm/lumina/model.py` (`JointAttention.forward_target_slice`, `JointTransformerBlock.forward_target_slice`).
- **Mechanism:** `unpatchify` discards caption and reference tokens after `final_layer`. Layer 29 computes full `K` and `V` for all tokens, but computes `Q`, attention output, FFN, and `final_layer` only for target layer tokens. In-place `rms_rope_`, `modulate`, and gated residual updates reduce temporary allocations.
- **Result:** Prunes `14.5%` of last-layer tokens in Stage 1 (11 layers) and `28.9%` in Stage 2 (4 layers), with bit-exact output.

---

## 3. Optional Pure-BF16 Speed Presets

Implemented in `custom_nodes/ming_speed_presets/__init__.py` as the **Ming-Image Speed Preset** ComfyUI node.

Both fast presets combine three training-free, pure-BF16 methods:

1. **First-Block Residual Cache (`FBCache`):** On every conditional call, the node runs `layers[0]` fresh and computes the relative L1 change of the first-block residual on target tokens. When the change falls below `0.14` (within steps `3..10`, never two steps in a row), the node skips `layers[1..29]` (`29` of `30` transformer blocks) and adds the cached target residual before running `final_layer` fresh. Cached steps drop from `5.63 s` to `0.33 s`.
2. **FasterCache CFG-Delta Reuse:** On selected middle steps, the node runs only the positive (`cond`) pass and reconstructs `v_uncond = v_cond - prev_delta`.
3. **Late-Step CFG=1.0 (Limited-Interval Guidance):** On late fine-detail steps where structure is already locked, the node skips `uncond` and runs `cond` only.

### Preset Schedules (12 Steps)

| Step (0-indexed) | `Balanced Fast (~1.5x)` | `Turbo Fast (~2x)` |
| :---: | :--- | :--- |
| `0` | Full `cond` + `uncond` (2 passes) | Full `cond` + `uncond` (2 passes) |
| `1` | Full `cond` + `uncond` (2 passes) | Full `cond` + `uncond` (2 passes) |
| `2` | Full `cond` + `uncond` (2 passes) | FasterCache `cond` only (1 pass) |
| `3` | FasterCache + FBCache hit (`0.33 s`) | FasterCache + FBCache hit (`0.33 s`) |
| `4` | Full `cond` + `uncond` (2 passes) | Full `cond` + `uncond` (2 passes, CFG refresh) |
| `5` | FasterCache + FBCache hit (`0.33 s`) | FasterCache + FBCache hit (`0.33 s`) |
| `6` | Full `cond` + `uncond` (2 passes) | FasterCache `cond` only (1 pass) |
| `7` | FasterCache + FBCache hit (`0.33 s`) | FasterCache + FBCache hit (`0.33 s`) |
| `8` | Full `cond` + `uncond` (2 passes) | CFG=1.0 `cond` only (1 pass) |
| `9` | FasterCache + FBCache hit (`0.33 s`) | CFG=1.0 + FBCache hit (`0.33 s`) |
| `10` | Full `cond` + `uncond` (2 passes) | CFG=1.0 `cond` only (1 pass) |
| `11` | CFG=1.0 `cond` only (1 pass, final polish) | CFG=1.0 `cond` only (1 pass, final polish) |
| **Total Full Passes** | **`15` full + `4` cached (`44.55 s`)** | **`11` full + `4` cached (`32.19 s`)** |

### Automatic State Reset and Low VRAM

- The node monitors `sigma` on each sampler call. When `sigma` increases or resets for a new generation, it clears all caches automatically.
- `FBCache` caches only conditional (`cond`) residuals and skips unconditional (`uncond`) caching. Peak VRAM stays at `18.02 GB` (`3.88 GB` free on RTX 3090).
