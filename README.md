# ComfyUI-MingImage-RTX3090-Fast (`research/pixel-art-rigging-and-speed`)

**Fast, verified inference for Ming-Image-0.2-Design-Layer on a 24 GB RTX 3090 — plus Pixel-Art Generation, Cutout Rigging, and Animation Research.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Formal Proofs: Lean 4.10.0](https://img.shields.io/badge/Lean_4.10.0-34_Theorems_Verified-brightgreen.svg)](formal/MingImageRTX3090Proofs.lean)
[![Speedup: Up to 4.42x](https://img.shields.io/badge/RTX_3090_Speedup-4.03x_BF16_%7C_4.42x_CK--INT8-orange.svg)](docs/PIXEL_ART_RIGGING_AND_SPEED_RESEARCH.md)

> **Research Branch (`research/pixel-art-rigging-and-speed`):** Documents **Ultra Fast TaylorSeer (`18.41 s`, `4.03×` BF16)**, **`--use-ck-attention` INT8 attention (`16.77 s`, `4.42×`)**, our end-to-end **WWII American Soldier pixel-art generation & 1:1 Ming-Image rigging pipeline**, and a live **Kimodo 3D Mocap vs. 8-Frame Classic Pixel Walk** animation study. Read the full illustrated writeup in **[docs/PIXEL_ART_RIGGING_AND_SPEED_RESEARCH.md](docs/PIXEL_ART_RIGGING_AND_SPEED_RESEARCH.md)**.

---

## Research Branch Highlights: Pixel-Art Soldier & Speed Findings

### 1. Speed Breakthrough: TaylorSeer-Lite + `comfy_kitchen` INT8 Attention (`--use-ck-attention`)

| Configuration | Attention Backend | DiT Time (`512×512`, 12L) | Speedup vs Stock (`74.2 s`) | PSNR / SSIM vs Exact BF16 |
| :--- | :---: | :---: | :---: | :---: |
| `Exact (Lossless)` | BF16 SDPA | `68.50 s` | `1.08×` | `inf dB` / `1.00000` |
| **`CK-INT8 + Exact`** | **`comfy_kitchen` INT8** | **`46.01 s`** | **`1.61×`** | `33.65 dB` / `0.99793` |
| `Turbo Fast (~2x)` | BF16 SDPA | `32.19 s` | `2.31×` | `45.82 dB` / `0.99987` |
| **`CK-INT8 + Turbo Fast`** | **`comfy_kitchen` INT8** | **`21.88 s`** | **`3.39×`** | `34.88 dB` / `0.99844` |
| **`Ultra Fast TaylorSeer (~3.7x)`** | **BF16 SDPA** | **`18.41 s`** | **`4.03×`** | **`41.12 dB` / `0.99963`** |
| **`CK-INT8 + Ultra Fast TaylorSeer`** | **`comfy_kitchen` INT8** | **`16.77 s`** | **`4.42×`** | `35.14 dB` / `0.99853` |

### 2. Pixel-First WWII Soldier Pipeline (`53×118` Front 3/4 & `56×118` Side Profile)

| Front 3/4 (`27 Parts`, `98.58%` Restack) | Side Profile (`22 Parts`, `99.35%` Restack) |
| :---: | :---: |
| ![WWII Soldier Front Layers](assets/pixel_research/soldier_front_ming_layers.png) | ![WWII Soldier Side Layers](assets/pixel_research/soldier_side_ming_layers.png) |

### 3. Animation Study: Kimodo 3D Mocap + IK vs. 8-Frame Classic Pixel Walk

![Kimodo vs 8-Frame Pixel Walk Comparison](assets/pixel_research/compare_kimodo_vs_pixel8_4x.gif)

| Front 3/4 Burst Fire | Side Profile Burst Fire |
| :---: | :---: |
| ![Front Burst Fire](assets/pixel_research/soldier_front_fire_burst_4x.gif) | ![Side Burst Fire](assets/pixel_research/soldier_side_fire_burst_4x.gif) |

👉 **Full step-by-step methodology, debug grids, parts audits, failure-mode analysis, and reproducible benchmarks:** [docs/PIXEL_ART_RIGGING_AND_SPEED_RESEARCH.md](docs/PIXEL_ART_RIGGING_AND_SPEED_RESEARCH.md)

---

## Contents

1. [Overview](#overview)
2. [Comparison with Upstream Ming-Image and Stock ComfyUI](#comparison-with-upstream-ming-image-and-stock-comfyui)
3. [Speed Presets](#speed-presets)
4. [Visual Quality Comparison](#visual-quality-comparison)
5. [Cutout Rigging, Hand/Finger Articulation, and Mouth Phonemes](#cutout-rigging-handfinger-articulation-and-mouth-phonemes)
6. [System Architecture](#system-architecture)
7. [Requirements](#requirements)
8. [Installation](#installation)
9. [Usage](#usage)
10. [PSU Safety and Hardware Limits](#psu-safety-and-hardware-limits)
11. [Formal Verification in Lean 4](#formal-verification-in-lean-4)
12. [Repository Contents](#repository-contents)

---

## Overview

This repository accelerates **Ming-Image-0.2-Design-Layer** inside **ComfyUI** on a single 24 GB consumer GPU (NVIDIA RTX 3090).

The upstream [inclusionAI/Ming-Image](https://github.com/inclusionAI/Ming-Image) repository targets a datacenter GPU with 80 GB of VRAM. This setup runs on 24 GB of VRAM with more than 5 GB of free memory headroom.

This project gives you two layers of acceleration:

1. **Permanent lossless core optimizations:** These changes reduce peak VRAM by up to `2.92 GB` and reduce runtime with zero pixel change (`PSNR = inf`, `SSIM = 1.0`).
2. **Optional pure-BF16 speed presets:** A ComfyUI node adds **Balanced Fast (~1.5x)** and **Turbo Fast (~2x)** modes without INT8 attention kernels.

All mathematical equivalences for the lossless changes have machine-checked proofs in **Lean 4.10.0** (34 theorems, 0 `sorry`, 0 custom axioms).

---

## Comparison with Upstream Ming-Image and Stock ComfyUI

The table below compares the official online repository, stock ComfyUI with quantized weights, and this repository.

| Metric | Upstream [inclusionAI/Ming-Image](https://github.com/inclusionAI/Ming-Image) | Stock [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) (`5f0c464`) | This Repo: `Exact (Lossless)` | This Repo: `Balanced Fast (~1.5x)` | This Repo: `Turbo Fast (~2x)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Target GPU VRAM** | `80 GB` (datacenter) | `24 GB` (RTX 3090) | `24 GB` (RTX 3090) | `24 GB` (RTX 3090) | `24 GB` (RTX 3090) |
| **Peak VRAM (Stage 2 TE, 512)** | `> 24 GB` (OOM on 3090) | `19.705 GB` (`2.19 GB` free) | **`17.050 GB` (`5.02 GB` free)** | `18.02 GB` (`3.9+ GB` free) | `18.02 GB` (`3.88 GB` free) |
| **Peak VRAM (Stage 2 TE, 768)** | `> 24 GB` (OOM on 3090) | `19.705 GB` (`2.63 GB` free) | **`16.782 GB` (`5.26 GB` free)** | — | — |
| **DiT Sampling Time (512, 11L, 12s)** | N/A on 24 GB GPU | `~74.2 s` | `~68.5 s` | **`44.55 s`** | **`32.19 s`** |
| **Sampling Speedup vs Exact** | — | `0.92×` | `1.00×` (exact baseline) | **`1.54×`** | **`2.13×`** |
| **Full 2-Stage Pipeline (512)** | N/A on 24 GB GPU | `104.661 s` | **`98.972 s`** (`-5.69 s`) | — | — |
| **Stage 1 DiT Time (768, 4s)** | N/A on 24 GB GPU | `111.725 s` | **`104.195 s`** (`-22.6 s` / 12s) | — | — |
| **Output Fidelity vs Baseline** | Reference BF16 | Reference Quantized | **`PSNR = inf` (`0.0` diff)** | **`49.15 dB` / `0.99994` SSIM** | **`45.82 dB` / `0.99987` SSIM** |
| **Attention Backend** | `flash_attention_2` | BF16 cuDNN SDPA | BF16 cuDNN SDPA | BF16 cuDNN SDPA | BF16 cuDNN SDPA |
| **Formal Proofs** | None | None | **34 Lean 4 theorems** | Pure BF16 hooks | Pure BF16 hooks |
| **Cutout Rigging + PSD Export** | Manual | Manual | Built-in (`--speed exact`) | Built-in (`--speed balanced`) | Built-in (`--speed turbo`) |

### Why This Setup Performs Better

1. **Chunked FP32 MoE Dequantization:** The stock text encoder dequantizes all 256 MoE experts at once (`3,072 MiB`). This patch processes 32 experts per chunk (`384 MiB`) and saves `2.65–2.92 GB` of peak VRAM with zero numeric error.
2. **Zero-VRAM Fused FFN (`w13`):** This patch merges `w1` and `w3` at load time across all 34 FFN blocks. It cuts activation rotations in half (`54 -> 27` per forward pass) with zero extra VRAM.
3. **Exact Cross-Step and CFG Caching:** This patch caches static `context_refiner` outputs (`24 -> 2` runs) and deduplicates `noise_refiner` across CFG (`24 -> 12` runs). Every cache hit uses an exact `torch.equal` check.
4. **Exact Dead-Token Pruning on the Last Layer:** Layer 29 and `final_layer` compute queries only for target layer tokens while keeping full keys and values. This change skips `14.5%` of tokens in Stage 1 and `28.9%` in Stage 2.
5. **Pure-BF16 FBCache + FasterCache Presets:** Optional speed presets skip redundant unconditional CFG passes and reuse stable middle-step transformer residuals. Cached steps drop from `5.63 s` to `0.33 s` (`17×` faster per step).

---

## Speed Presets

The **Ming-Image Speed Preset** node gives you four clear options.

| Preset Name (ComfyUI UI) | CLI Flag | DiT Passes (12 Steps) | Sampling Time (512, 11L) | PSNR / SSIM vs Exact | Recommended Use |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Exact (Lossless)`** | `--speed exact` | `24` full | `~68.5 s` | `inf dB` / `1.000000` | Final bit-exact output |
| **`Balanced Fast (~1.5x)`** | `--speed balanced` | `15` full + `4` cached | `44.55 s` | `49.15 dB` / `0.999942` | Production assets with occluded parts |
| **`Turbo Fast (~2x)`** | `--speed turbo` | `11` full + `4` cached | `24.4–32.2 s` | `45.82 dB` / `0.999874` | Fast iteration and daily 2D rigging |
| **`Ultra Fast TaylorSeer (~3.7x)`** | `--speed ultra` | `8` full + `6` forecasted | **`18.41 s`** | **`41.12 dB` / `0.999628`** | Rapid prototyping & fast layout previews (damped TaylorSeer-Lite, `+1.13 dB` over 0th-order FBCache) |

> **NOTE:** All four presets run in pure BF16 with cuDNN SDPA. None of the presets use INT8 attention.

---

## Visual Quality Comparison

All images below show the full 3-pass side-profile cutout rigging pipeline (`512×512`, `seed=42`, `cfg=2.0`, Stage 1 + Near Arm + Far Arm + circular joint splits + lossless PSD export) on an RTX 3090.

The pipeline outputs **18 independent RGBA layers**: Hair, Eye/Brow, Head Base, Torso (cleanly inpainted behind the near arm), Pelvis Cap, Near/Far Upper Arms, Near/Far Forearms, Near/Far Hands, Near/Far Thighs, Near/Far Shins, Near/Far Brown Shoes, and Background.

### Full 18-Layer Restack and Zoomed Detail Crops

`Exact (Lossless)` finishes the complete 3-pass rig in `140.4 s`. `Turbo Fast (~2x)` finishes the same 18-layer rig in `86.8 s` (`1.62×` faster end-to-end, `-53.6 s` saved, `40.56 dB` PSNR / `0.99924` SSIM) with visually identical outlines, hair spikes, hands, knees, and shoes.

![Full 18-layer restack comparison with zoomed crops](assets/man_exact_vs_turbo_sidebyside.png)

### Articulated Joint Splits (Hands, Elbows, Torso, Pelvis, Knees, Ankles)

Every limb splits at its anatomical joint with a circular cap overlap so bones rotate without gaps:
- **Arms:** AI wrist split (`Near/Far_Hand`) and circular elbow-cap split (`Near/Far_UpperArm`, `Near/Far_Forearm`).
- **Torso and Pelvis:** Cleanly inpainted `Torso` and rounded `Pelvis_Cap` bridge.
- **Legs:** Circular knee-cap split (`Near/Far_Thigh`, `Near/Far_Shin`) and ankle cuff split (`Near/Far_Shoe`).

![Articulated joint splits zoomed comparison](assets/man_joints_breakdown.png)

### Complete 18-Layer Cutout Rig Sheets: Exact (`140.4 s`) vs Turbo Fast (`86.8 s`)

| `Exact (Lossless)` — Full 18-Layer Rig (`140.4 s`) | `Turbo Fast (~2x)` — Full 18-Layer Rig (`86.8 s`) |
| :---: | :---: |
| ![Exact Lossless 18-Layer Cutout Rig](assets/man_full_rig_exact.png) | ![Turbo Fast 18-Layer Cutout Rig](assets/man_full_rig_turbo.png) |

---

## Cutout Rigging, Hand/Finger Articulation, and Mouth Phonemes

This repository includes an end-to-end rigging and animation suite built around the same character:

### 1. Side-Profile 18-Layer Rig, Realistic Walk, and Unified Expressive Walk (Walk + Talk + Fist)

1. [scripts/rig_side_profile.py](scripts/rig_side_profile.py) runs 3 `Turbo Fast (~2x)` Ming-Image passes in **`86.8 s`** (`62.1 s` Stage 1 + `12.4 s` Near Arm + `12.3 s` Far Arm) to export **18 articulated RGBA layers**, a verified `.psd`, and `rig_skeleton.json`.
2. [scripts/animate_side_walk.py](scripts/animate_side_walk.py) renders the standard biomechanical walk cycle (heel-strike/toe-off ankle roll, natural knee flexion, exact ground-contact pelvis solver, opposite arm swing, head stabilization, and eye blink).
3. [scripts/animate_side_walk_expressive.py](scripts/animate_side_walk_expressive.py) mounts BOTH the **7-viseme mouth phoneme head** onto his live `M_head` bone and the **12-layer articulated 5-finger hands** onto his live swinging wrists so he walks, speaks phonemes, and clenches/opens his fists in one animation.

| Standard Biomechanical Walk Cycle | Unified Walk + Phoneme Speech + Clenching/Opening Fists |
| :---: | :---: |
| ![Realistic Side-Profile Walk Cycle](assets/spiky_man_walk_cycle.gif) | ![Unified Walk + Talk + Fist Clench/Open](assets/man_walk_talk_fist.gif) |

![Unified Walk + Talk + Fist 8-Frame Breakdown](assets/man_walk_talk_fist_8frames.png)

![8-Phase Biomechanical Walk Cycle](assets/spiky_man_walk_8phases.png)

### 2. Individual Articulated Fingers (Open Hand ↔ Clenched Fist)

Full-body `512×512` frames leave only ~4 pixels per finger, so individual digits need a dedicated close-up rig:

1. [scripts/rig_hand_fingers.py](scripts/rig_hand_fingers.py) uses Euclidean distance-transform palm isolation and morphological opening to split an open 5-finger hand (left or right) into **12 lossless RGBA layers** (`Palm_Wrist`, plus `Proximal` and `Distal` phalanges with circular MCP/PIP knuckle caps for `Thumb`, `Index`, `Middle`, `Ring`, and `Pinky`), a verified 12-layer `.psd`, and `hand_skeleton.json`.
2. [scripts/animate_hand_fist.py](scripts/animate_hand_fist.py) animates a staggered fist clench and release: Pinky → Ring → Middle → Index adduct and fold across the palm first, the Thumb sweeps across the front to lock the fist, and the Thumb unhooks first when opening back to a flat hand.

| Live Looping Open Hand ↔ Clenched Fist (12-Layer Rig) | 6-Stage Fist Clench and Release Breakdown |
| :---: | :---: |
| ![Open Hand to Clenched Fist Animation](assets/man_hand_fist_cycle.gif) | ![6-Stage Fist Curl and Uncurl Breakdown](assets/man_hand_fist_6stages.png) |

![12-Layer Individual Finger Cutout Rig Sheet](assets/man_hand_12layers_sheet.png)

### 3. Mouth Phoneme (Viseme) Lip-Sync Rig

1. [scripts/rig_mouth_phonemes.py](scripts/rig_mouth_phonemes.py) extracts and aligns **7 mouth phoneme visemes** (`closed`, `open`, `wide`, `pucker`, `bite`, `tongue`, `closed_blink`) using upper-head registration so the head stays rock-steady with zero jitter while speaking.
2. It also runs Ming-Image (`Turbo Fast (~2x)`) to separate the articulated head from the neck/collar, exports a verified 7-layer `.psd` and `phoneme_map.json` (ARPAbet phoneme → viseme table), and renders a synchronized lip-sync talking animation.

| Live Looping Mouth Phoneme Lip-Sync Demo | Aligned 7-Viseme Phoneme Rig Set |
| :---: | :---: |
| ![Mouth Phoneme Lip-Sync Animation](assets/man_mouth_phonemes.gif) | ![Aligned 7-Viseme Mouth Phoneme Sheet](assets/man_phonemes_sheet.png) |

Read [docs/RIGGING_AND_ANIMATION.md](docs/RIGGING_AND_ANIMATION.md) for the full bone hierarchy, fist curl controls, phoneme map, and CLI commands.

---

## System Architecture

```mermaid
flowchart LR
    A["Input Image + Prompt"] --> B["Ling-Mini-2.0 Text Encoder<br/>32-Expert Chunked FP32 MoE<br/>(-2.65 to -2.92 GB VRAM)"]
    A --> C["Ming VAE Encoder (BF16)"]
    B --> D["NextDiT (w13 Fused FFN + Exact Caches)"]
    C --> D
    D --> E{"Ming-Image Speed Preset"}
    E -->|"Exact (Lossless)"| F["24 Full BF16 Passes<br/>PSNR = inf"]
    E -->|"Balanced Fast (~1.5x)"| G["15 Full + 4 Cached (0.33s)<br/>PSNR = 49.15 dB"]
    E -->|"Turbo Fast (~2x)"| H["11 Full + 4 Cached (0.33s)<br/>PSNR = 45.82 dB"]
    F --> I["Last-Layer Dead-Token Prune + VAE Decode"]
    G --> I
    H --> I
    I --> J["18-24 Articulated RGBA Layers + Lossless PSD + 2D FK Walk"]
```

Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full implementation details.

---

## Requirements

- **GPU:** NVIDIA CUDA GPU with 24 GB of VRAM (tested on RTX 3090, `sm_86`).
- **Base Software:** [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) (patch tested on commit `5f0c464`), Python 3.12, PyTorch with cuDNN SDPA, and `comfy_kitchen`.
- **Model Weights (download separately into your ComfyUI `models/` folders):**
  - `models/diffusion_models/ming_image_0.2_design_layer_yebisu_int8_bf16mix.safetensors`
  - `models/text_encoders/ming_image_0.2_ling_mini_2.0_layer_yebisu_w4a8_mix.safetensors`
  - `models/vae/ming_image_vae_bf16.safetensors`
- **Optional (for formal proof check):** Lean `v4.10.0`.
- **Optional (for PSD export):** `Pillow`, `numpy`, `scipy`.

---

## Installation

### Windows (PowerShell)

1. Clone this repository.
```powershell
git clone https://github.com/matteo101man/ComfyUI-MingImage-RTX3090-Fast.git
cd ComfyUI-MingImage-RTX3090-Fast
```
2. Run the install script and point it to your ComfyUI folder.
```powershell
.\install.ps1 -ComfyDir "F:\ComfyUI-MingImage"
```
3. If your ComfyUI commit differs from `5f0c464`, copy the overlay files directly instead.
```powershell
.\install.ps1 -ComfyDir "F:\ComfyUI-MingImage" -UseOverlay
```

### Linux or macOS

1. Clone this repository.
```bash
git clone https://github.com/matteo101man/ComfyUI-MingImage-RTX3090-Fast.git
cd ComfyUI-MingImage-RTX3090-Fast
```
2. Run the install script with your ComfyUI path.
```bash
./install.sh /path/to/ComfyUI
```
3. To copy overlay files instead of `git apply`, add `--overlay`.
```bash
./install.sh /path/to/ComfyUI --overlay
```

---

## Usage

### Option 1: ComfyUI Graphical Interface

1. Start ComfyUI normally with the default `cudaMallocAsync` allocator.
2. Load your Ming-Image-0.2-Design-Layer workflow.
3. Add the **Ming-Image Speed Preset** node (`Ming-Image/Acceleration`).
4. Connect the output of `ModelSamplingFlux` to the `model` input of **Ming-Image Speed Preset**.
5. Connect the output of **Ming-Image Speed Preset** to the `model` input of `KSampler`.
6. Select `Exact (Lossless)`, `Balanced Fast (~1.5x)`, or `Turbo Fast (~2x)`.
7. Queue the prompt.

> **NOTE:** Do not pass `--fast autotune`. That flag disables `cudaMallocAsync` on Windows and adds `0.70 GB` of reserved VRAM.

### Option 2: Automated Cutout Rigging CLI

Run the 2-stage cutout rigging and PSD export script with your chosen speed mode.

```powershell
# Bit-exact lossless (default)
python scripts/rig_character_default.py path\to\character.png --speed exact

# Balanced Fast (~1.5x sampling, 49.15 dB PSNR)
python scripts/rig_character_default.py path\to\character.png --speed balanced

# Turbo Fast (~2x sampling, 45.82 dB PSNR)
python scripts/rig_character_default.py path\to\character.png --speed turbo
```

### Disabling Lossless Optimizations for A/B Testing

Set `MING_DISABLE_LOSSLESS_OPT=1` before you start ComfyUI to restore stock behavior.

---

## PSU Safety and Hardware Limits

> **CAUTION:** Do not use `--use-ck-attention` or `comfy_kitchen.sol_attn` on an RTX 3090 with a sensitive power supply. Both backends quantize attention to INT8 and fire all 82 SMs on full-rate INT8 Tensor Cores (`1,024 MAC/clk/SM`). That workload can cause microsecond power spikes (500–600 W) that trip PSU Over-Current Protection (`Kernel-Power` Event ID 41, `BugcheckCode = 0`).

This repository avoids that failure mode completely:

- All lossless optimizations and all speed presets stay on **BF16 cuDNN SDPA** (`256 FMA/clk/SM`).
- `Balanced Fast (~1.5x)` and `Turbo Fast (~2x)` **reduce** total GPU work by skipping redundant passes and blocks.
- The benchmark script blocks `--use-ck-attention` and `--use-sage-attention` with a hard runtime check.

---

## Formal Verification in Lean 4

[formal/MingImageRTX3090Proofs.lean](formal/MingImageRTX3090Proofs.lean) contains **34 machine-checked theorems** that prove the mathematical exactness of every lossless optimization:

- Concatenated FFN linear projection (`w13`) equivalence.
- Chunked FP32 MoE accumulation equivalence across 32-expert partitions.
- Last-layer dead-token query pruning equivalence (`Q` target slice, full `K` and `V`).
- Cross-step static context cache and CFG `noise_refiner` deduplication equivalence.
- Native causal SDPA equivalence without padding tokens.
- Exact VRAM budget and FLOP reduction bounds.

To check the proofs locally with Lean 4.10.0:

```bash
lean formal/MingImageRTX3090Proofs.lean
```

Expected result: exit code `0`, 0 errors, 0 warnings, 0 `sorry`, 0 custom axioms.

---

## Repository Contents

| Path | Purpose |
| :--- | :--- |
| [patches/ming_lossless_rtx3090.patch](patches/ming_lossless_rtx3090.patch) | Clean `git diff` patch against `Comfy-Org/ComfyUI@5f0c464` |
| [comfy_overlay/](comfy_overlay/) | Full modified core files for direct copy installation |
| [custom_nodes/ming_speed_presets/\_\_init\_\_.py](custom_nodes/ming_speed_presets/__init__.py) | `Ming-Image Speed Preset` ComfyUI custom node |
| [formal/MingImageRTX3090Proofs.lean](formal/MingImageRTX3090Proofs.lean) | 34 verified Lean 4.10.0 theorems |
| [scripts/rig_character_default.py](scripts/rig_character_default.py) | Front T-pose 24-layer cutout rigging CLI with `--speed exact\|balanced\|turbo` |
| [scripts/rig_side_profile.py](scripts/rig_side_profile.py) | 90° side-profile 18-layer cutout rigging CLI + `rig_skeleton.json` exporter |
| [scripts/animate_side_walk.py](scripts/animate_side_walk.py) | 2D FK biomechanical walk animator (GIF, 60 FPS MP4, 8-phase sheet) |
| [scripts/animate_side_walk_expressive.py](scripts/animate_side_walk_expressive.py) | Unified walk + mounted 7-viseme talking mouth + 12-layer clenching/opening fists |
| [scripts/rig_hand_fingers.py](scripts/rig_hand_fingers.py) | 12-layer individual finger hand rigger + `hand_skeleton.json` exporter |
| [scripts/animate_hand_fist.py](scripts/animate_hand_fist.py) | Staggered Open-Hand ↔ Clenched-Fist animator (GIF, 60 FPS MP4, 6-stage sheet) |
| [scripts/rig_mouth_phonemes.py](scripts/rig_mouth_phonemes.py) | 7-viseme mouth phoneme rigger, `phoneme_map.json`, and lip-sync animator |
| [scripts/layers_to_psd.py](scripts/layers_to_psd.py) | Lossless-verified multi-layer PSD exporter |
| [benchmarks/](benchmarks/) | Reproducible benchmark scripts and verified JSON logs |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Technical design guide |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Complete benchmark tables and test steps |
| [docs/RIGGING_AND_ANIMATION.md](docs/RIGGING_AND_ANIMATION.md) | Cutout rigging and 2D FK walk animation guide |

---

## License

This repository uses the [MIT License](LICENSE). Model weights belong to [inclusionAI](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer) under their respective license.
