# Benchmarks and Verification

All measurements ran on a single NVIDIA RTX 3090 (24 GB VRAM, stock 350 W power limit, Windows, `cudaMallocAsync`, PyTorch + cuDNN BF16 SDPA).

---

## 1. Phase 1: Lossless Core Optimizations vs Stock ComfyUI

Test workflow: 2-stage character decomposition (`Stage 1`: 11 layers, `Stage 2`: 4 layers, `cfg=2.0`, `seed=42`, Euler `simple`).

### 512×512 (12 Steps)

| Metric | Stock ComfyUI (`5f0c464`) | Optimized `Exact (Lossless)` | Delta |
| :--- | :---: | :---: | :---: |
| **Total 2-Stage Time** | `104.661 s` | **`98.972 s`** | **`-5.69 s`** |
| **Stage 2 TE Peak VRAM** | `19.705 GB` | **`17.050 GB`** | **`-2.655 GB`** |
| **Stage 2 Free VRAM** | `2.19 GB` | **`5.02 GB`** | **`+2.83 GB`** |
| **PSNR vs Stock** | Reference | **`inf dB`** | Exact |
| **SSIM vs Stock** | Reference | **`1.000000`** | Exact |
| **Max Pixel / Latent Diff** | Reference | **`0.0` / `0.0`** | Bit-exact |

Source logs: [result_baseline_512.json](../benchmarks/results/result_baseline_512.json), [result_opt_lossless_async_512.json](../benchmarks/results/result_opt_lossless_async_512.json).

### 768×768 (4-Step Measurement)

| Metric | Stock ComfyUI (`5f0c464`) | Optimized `Exact (Lossless)` | Delta |
| :--- | :---: | :---: | :---: |
| **Stage 1 DiT Time (4 steps)** | `111.725 s` | **`104.195 s`** | **`-7.53 s`** (`~-22.6 s` over 12 steps) |
| **Stage 2 TE Peak VRAM** | `19.705 GB` | **`16.782 GB`** | **`-2.923 GB`** |
| **Stage 2 Free VRAM** | `2.63 GB` | **`5.26 GB`** | **`+2.63 GB`** |
| **PSNR / SSIM / Max Diff** | Reference | **`inf dB` / `1.0` / `0.0`** | Bit-exact |

Source logs: [result_baseline_768_4s.json](../benchmarks/results/result_baseline_768_4s.json), [result_opt_lossless_768_4s.json](../benchmarks/results/result_opt_lossless_768_4s.json).

---

## 2. Phase 2: Pure-BF16 Approximate Speed Modes

Test workflow: Stage 1 character decomposition (`512×512`, 11 layers, `cfg=2.0`, `seed=42`, Euler `simple`) against `00_lossless_exact`.

| Mode / Preset | Full DiT Passes | DiT Sample Time | Speedup | Peak VRAM | PSNR (dB) | SSIM | Exact u8 | ≤ ±1 u8 | ≤ ±3 u8 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `00_lossless_exact` (`Exact (Lossless)`) | `24` | `~68.5 s` | `1.00×` | `17.42 GB` | `inf` | `1.000000` | `100.0%` | `100.0%` | `100.0%` |
| `01_bf16_fastercache` | `19` | `~54.2 s` | `~1.26×` | `17.52 GB` | `53.13` | `0.999976` | `81.06%` | `98.13%` | `99.89%` |
| `03_bf16_fbcache_fc` (`Balanced Fast (~1.5x)`) | `15` (+4 × `0.33s`) | **`44.55 s`** | **`1.54×`** | `18.21 GB` | **`49.15`** | **`0.999942`** | `79.08%` | `97.85%` | `99.79%` |
| `05_bf16_sweetspot_11pass` (`Turbo Fast (~2x)`) | `11` (+4 × `0.33s`) | **`33.67 s`** (`32.19 s` node) | **`2.03×–2.13×`** | **`18.02 GB`** (node) | **`45.82`** | **`0.999874`** | `78.82%` | — | **`99.76%`** |
| `04_bf16_turbo_10pass` (rejected) | `10` (+5 × `0.33s`) | `30.76 s` | `2.23×` | `18.21 GB` | `38.75` | `0.999358` | `75.81%` | — | `99.57%` |
| `02_bf16_8step` (rejected) | `16` | `~45.8 s` | `~1.50×` | `17.42 GB` | `35.01` | `0.998480` | `67.56%` | — | `99.54%` |

### Per-Layer PSNR (dB)

| Layer | `01_fastercache` | `Balanced Fast (~1.5x)` | `Turbo Fast (~2x)` | `04_turbo_10pass` | `02_8step` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `00_Composite` | `54.67` | `54.80` | `54.62` | `54.57` | `51.50` |
| `01_Front_Hair` | `55.95` | `54.22` | `54.95` | `54.29` | `52.88` |
| `02_Eyes_Brows` | `52.46` | `48.33` | `49.79` | `50.12` | `50.00` |
| `03_Nose` | `52.77` | `52.50` | `52.10` | `52.17` | `50.33` |
| `04_Mouth` | `51.25` | `47.12` | `44.75` | `48.93` | `46.80` |
| `05_Head_Base` | `53.20` | `51.88` | `51.58` | `49.76` | `49.73` |
| `06_Topwear` | `55.20` | `52.88` | `51.69` | `52.85` | `51.86` |
| `07_Arms_Hands` | `55.14` | `52.31` | `52.97` | `53.45` | `50.86` |
| `08_Bottomwear` | `51.58` | `43.76` | `38.36` | `28.43` | `37.79` |
| `09_Legs_Shoes` | `50.09` | `45.15` | `42.98` | `40.48` | `24.52` |
| `10_Back_Hair` | `53.94` | `51.99` | `43.97` | `47.87` | `50.65` |
| `11_Background` | `56.32` | `55.97` | `55.94` | `55.55` | `55.57` |

---

## 3. Full 24-Layer Articulated Cutout Rig (End-to-End 4-Pass Pipeline)

Test command: `rig_character_default.py user_ref_tpose_buns.png --size 512 --split-backhair-ribbons` (includes temporary ComfyUI startup, cold weight load, Stage 1 + 3 Stage 2 passes, joint splits for hands/elbows/knees/ankles/ribbons, and verified 24-layer PSD export).

| Stage | `Exact (Lossless)` | `Turbo Fast (~2x)` | Speedup |
| :--- | :---: | :---: | :---: |
| Stage 1 (11 layers, incl. cold load) | `98.3 s` | `61.3 s` | `1.60×` |
| Stage 2 Arms (4 layers → Hands/Forearms/UpperArms) | `26.8 s` | `17.2 s` | `1.56×` |
| Stage 2 Pants (3 layers → Pelvis/Thighs/Shins) | `21.8 s` | `12.6 s` | `1.73×` |
| Stage 2 Back Hair (3 layers → Buns/Ribbons) | `21.8 s` | `12.4 s` | `1.76×` |
| **Total 4-Pass 24-Layer Rig** | **`168.7 s`** | **`103.5 s`** | **`1.63×` (`-65.2 s`)** |
| **24-Layer Restack PSNR vs Exact** | `inf dB` | **`39.94 dB`** | Visually identical |

---

## 4. Production Node End-to-End Verification

Running `benchmarks/verify_speed_node.py` directly through `MingImageSpeedPreset().apply(model, "Turbo Fast (~2x)")` produced:

```text
NODE VERIFY [Turbo Fast (~2x)]: DiT_sample=32.189s Peak=18.02GB Free=3.876GB
  vs Exact Lossless: PSNR=45.82dB SSIM=0.999874 <=3u8=99.76%
  vs Benchmark Ref:  PSNR=infdB max_abs=0.0
```

---

## 5. Reproduction Steps

1. Install the patch and custom node into your ComfyUI directory.
2. Place a test image inside `ComfyUI/input/`.
3. Run the exact reference benchmark:
```powershell
python benchmarks/compare_modes_on_image.py --tag 00_lossless_exact --image your_image.png
```
4. Run the `Balanced Fast (~1.5x)` benchmark:
```powershell
python benchmarks/compare_modes_on_image.py --tag balanced --image your_image.png --fastercache-steps 3,5,7,9 --cfg1-steps 11 --fbcache-thresh 0.14 --fbcache-start 3 --fbcache-end 10 --compare-ref benchmarks/user_ref_compare/00_lossless_exact
```
5. Run the `Turbo Fast (~2x)` benchmark:
```powershell
python benchmarks/compare_modes_on_image.py --tag turbo --image your_image.png --fastercache-steps 2,3,5,6,7 --cfg1-steps 8,9,10,11 --fbcache-thresh 0.14 --fbcache-start 3 --fbcache-end 10 --compare-ref benchmarks/user_ref_compare/00_lossless_exact
```
