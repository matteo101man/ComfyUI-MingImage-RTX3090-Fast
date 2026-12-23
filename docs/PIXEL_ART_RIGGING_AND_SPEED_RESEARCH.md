# Pixel-Art Generation, Ming-Image Cutout Rigging & RTX 3090 Speed Research

This research branch documents our end-to-end experiments on **ComfyUI + Ming-Image-0.2-Design-Layer** (RTX 3090 24 GB, CUDA 13, PyTorch 2.14.1), covering three linked areas:

1. **Inference Acceleration:** Damped 1st-order **TaylorSeer-Lite** (`Ultra Fast TaylorSeer (~3.7x)`) + **`comfy_kitchen` INT8 Attention (`--use-ck-attention`)**, pushing 12-layer Ming-Image down to **`16.77 s` (`4.42×` faster than stock `74.2 s`)**.
2. **Pixel-First Character Pipeline (WWII American Soldier Case Study):** Generating style-locked multi-view pixel sprites (Front 3/4 + Side Profile), exact sub-pixel grid snapping (`10.498 px` isotropic pitch, shared 19-color palette), integer-upscaled Ming-Image decomposition, and `98.6%–99.4%` exact-restack articulated rigs (`27 parts` Front, `22 parts` Side).
3. **Pixel-Art Animation Craft (Kimodo 3D Mocap vs. 8-Frame Classic Pixel Walk):** Diagnosing why naive cutout FK looks broken, solving ground-locked 2-bone leg IK + bloused ankles + zero-shimmer integer upper-body contrapposto, and comparing **Kimodo SOMA-77 3D mocap** side-by-side against an **8-frame Richard Williams pixel walk**.

---

## 1. Speed & Attention Kernel Research (RTX 3090, 350 W TDP)

### 1.1 Attention Kernel Microbenchmark (`B=1, H=30, L=8192, D=128, BF16`)

Using the built-in `comfy_kitchen` wheel already shipped with ComfyUI (zero extra pip dependencies):

| Attention Kernel | Latency (10-run avg) | Speedup vs BF16 SDPA | Mean Abs Error vs BF16 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `torch.nn.functional.scaled_dot_product_attention` (BF16) | `20.34 ms` | `1.00×` | `0.00000` | Exact pure-BF16 baseline |
| **`comfy_kitchen.int8_attention`** (`--use-ck-attention`) | **`7.48 ms`** | **`2.72×`** | **`0.00023`** | Near-lossless precision, drop-in via CLI flag |
| `comfy_kitchen.sol_attn` (BLHD sparse + INT8) | `2.62 ms` | `7.76×` | `0.01088` | Fastest raw kernel, higher approximation error |

> **Hardware Note:** Earlier builds capped RTX 3090 power at `250 W` and avoided INT8 attention due to transient OCP trips on an older PSU. With an upgraded PSU running full `350 W` TDP and pinned memory enabled, `--use-ck-attention` ran back-to-back full Ming-Image suites with zero instability.

### 1.2 Damped 1st-Order TaylorSeer-Lite (`Ultra Fast TaylorSeer (~3.7x)`)

Standard 12-step Ming-Image flow trajectories have large step sizes (`Δt`), causing aggressive Taylor extrapolation (`alpha = 0.75`) to overshoot (`36.41 dB` vs `39.99 dB` 0th-order FBCache). An empirical damping sweep (`benchmarks/bench_taylorseer.py`) found **`alpha = 0.20`** as the sweet spot: **8 full passes + 6 Taylor-forecasted skips** hits **`41.12 dB` PSNR (`+1.13 dB` over 0th-order FBCache)** at **`18.41 s`** in pure BF16.

### 1.3 Full End-to-End Ming-Image Benchmark (`512×512`, 12 Layers, 12 Steps, `seed=42`)

Reproducible scripts: [benchmarks/bench_taylorseer.py](../benchmarks/bench_taylorseer.py) and [benchmarks/bench_ck_int8_attn.py](../benchmarks/bench_ck_int8_attn.py).

| Configuration | Attention Backend | DiT Time | Speedup vs Stock (`74.2 s`) | PSNR vs Exact BF16 | SSIM | `<= 3/255` | Peak / Free VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock ComfyUI (Quantized) | BF16 SDPA | `74.20 s` | `1.00×` | `inf` | `1.000000` | `100.00%` | `19.71 / 2.19 GB` |
| `Exact (Lossless)` | BF16 SDPA | `68.50 s` | `1.08×` | `inf` | `1.000000` | `100.00%` | `17.05 / 5.02 GB` |
| **`CK-INT8 + Exact`** | **`comfy_kitchen` INT8** | **`46.01 s`** | **`1.61×`** | `33.65 dB` | `0.997925` | `98.62%` | `17.89 / 4.17 GB` |
| `Balanced Fast (~1.5x)` | BF16 SDPA | `44.55 s` | `1.67×` | `49.15 dB` | `0.999942` | `99.98%` | `18.02 / 3.90 GB` |
| `Turbo Fast (~2x)` | BF16 SDPA | `32.19 s` | `2.31×` | `45.82 dB` | `0.999874` | `99.95%` | `18.02 / 3.88 GB` |
| **`CK-INT8 + Turbo Fast`** | **`comfy_kitchen` INT8** | **`21.88 s`** | **`3.39×`** | `34.88 dB` | `0.998438` | `98.94%` | `18.02 / 4.04 GB` |
| **`Ultra Fast TaylorSeer (~3.7x)`** | **BF16 SDPA** | **`18.41 s`** | **`4.03×`** | **`41.12 dB`** | **`0.999628`** | **`99.61%`** | **`17.98 / 4.07 GB`** |
| **`CK-INT8 + Ultra Fast TaylorSeer`** | **`comfy_kitchen` INT8** | **`16.77 s`** | **`4.42×`** | `35.14 dB` | `0.998528` | `98.97%` | `18.11 / 3.95 GB` |

**Takeaway:** For **pixel-art sprites** (which are subsequently median-snapped back onto a 1:1 grid and palette-locked to 19 exact colors), `CK-INT8 + Ultra Fast TaylorSeer` gives **`4.42×` speedup** with zero visible degradation after pixel-snapping — Stage 2 leg splits complete in **`13.3 s`**!

---

## 2. How We Generated & Rigged the WWII American Soldier

```mermaid
flowchart LR
    A["1. Style-Locked Image Gen<br/>(Front 3/4 + Side Profile)<br/>Pure #FFFFFF backdrop"] --> B["2. Exact 1:1 Grid Snap<br/>Gradient-comb pitch 10.498px<br/>Inner-cell median + 19-color lock"]
    B --> C["3. Integer 7x Upscale<br/>416x896 / 448x896 canvas<br/>Nearest-neighbor"]
    C --> D["4. Ming-Image 0.2<br/>Ultra Fast TaylorSeer + CK-INT8<br/>9-layer S1 + 3-layer S2 legs"]
    D --> E["5. Per-Cell Median Snap<br/>Back to exact 53x118 / 56x118<br/>Shared 19-color palette"]
    E --> F["6. Articulated Rig Builder<br/>Pin visible orig + keep AI inpaint<br/>Joint caps -> 27 / 22 parts"]
    F --> G["7. Ground-Locked 2-Bone IK<br/>0-deg integer upper body<br/>Scale3x RotSprite legs"]
```

All reproducible scripts for this case study live in [research/pixel_soldier_pipeline/](../research/pixel_soldier_pipeline/).

### Step 1: Style-Locked Multi-View Sprite Generation

We generated both views using a style reference (`PixelFirst_Businessman`, chunky `114 px` tall 32-bit pixel art with crisp 1px black outlines on pure `#FFFFFF`) paired with a WWII US Army GI uniform/M1A1 Thompson reference:
- **Front 3/4 view:** Olive-drab M1 steel helmet + chinstrap, M1943 field jacket with suspenders & khaki web ammo pouches, baggy trousers, brown lace-up boots, walnut-and-gunmetal M1A1 Thompson SMG held at ready.
- **Side profile view:** Facing right, matching the exact uniform, helmet, weapon silhouette, and staggered side-profile leg readability.

| Front 3/4 Raw Generation (`756×1344`) | Side Profile Raw Generation (`756×1344`) |
| :---: | :---: |
| ![WWII Soldier Front Raw](../assets/pixel_research/soldier_front_raw.jpg) | ![WWII Soldier Side Raw](../assets/pixel_research/soldier_side_raw.jpg) |

### Step 2: Sub-Pixel Grid Detection & Shared 19-Color Palette Lock

AI image generators output upscaled pixel art with slight JPEG ringing on cell borders. Instead of naive bilinear/nearest downscaling, `pixel_snap.py`:
1. Computes horizontal/vertical gradient combs to detect the exact sub-pixel grid pitch (`p_min=8.0, p_max=14.5`, avoiding `2×` harmonics). Both views independently locked onto **`px = 10.498 px, py = 10.498 px`** (exact `114 px` character height!).
2. Samples the **median RGB of the inner 50% of each cell**, completely eliminating JPEG ringing along pixel edges.
3. Flood-fills exterior white background while preserving eye sclera (`y = 16`) and explicitly clearing interior background holes (such as the 41-pixel gap between the staggered side-profile boots).
4. Locks **both views** to the exact same **19-color military palette** (`#000000`, `#ffffff`, olive drab ramp, khaki webbing ramp, walnut/boot leather ramp, gunmetal ramp, peach skin ramp).

| Front 3/4 — `53×118` (`49×114` span, 8× audit grid) | Side Profile — `56×118` (`52×114` span, 8× audit grid) |
| :---: | :---: |
| ![Front 8x Debug Grid](../assets/pixel_research/soldier_front_debug_grid_8x.png) | ![Side 8x Debug Grid](../assets/pixel_research/soldier_side_debug_grid_8x.png) |

### Step 3: Integer `7×` Ming-Image Decomposition (`Ultra Fast TaylorSeer` & `CK-INT8`)

We stage each 1× RGBA sprite onto a pure white canvas at exact **`7×` integer nearest-neighbor scale** (`416×896` for Front, `448×896` for Side), run Ming-Image-0.2-Design-Layer, and median-snap every RGBA output layer back onto the exact `1×` pixel grid using the shared 19-color palette:
- **Front 3/4 (`Ultra Fast TaylorSeer`, pure BF16):** `36.6 s` Stage 1 (9 layers, cold load) + `13.7 s` Stage 2 (3 layers, warm) = **`50.3 s` total**. Ming-Image cleanly inpainted the entire M1943 field jacket, suspenders, and belt pouches *behind* the Thompson SMG and arms!
- **Side Profile (`CK-INT8 + Ultra Fast TaylorSeer`):** `45.0 s` Stage 1 (9 layers, cold load) + `13.3 s` Stage 2 (3 layers, warm). Notably, Stage 1 already cleanly separated the **near cargo-pocket leg** from the **far forward leg** (with upper thigh AI-inpainted behind the near leg!) and cleanly isolated the horizontal M1A1 Thompson SMG behind both hands.

#### Front 3/4 — Snapped Ming-Image Layers
![Front Ming-Image Layers](../assets/pixel_research/soldier_front_ming_layers.png)

#### Side Profile — Snapped Ming-Image Layers
![Side Ming-Image Layers](../assets/pixel_research/soldier_side_ming_layers.png)

### Step 4: Articulated Multi-Part Cutout Rigging (`98.6%` / `99.4%` Exact Restack)

`build_parts_from_ming.py` combines the best of both worlds:
- **Pin visible top-layer pixels directly to the exact `1×` source sprite** (guaranteeing zero color drift).
- **Preserve Ming-Image's AI-inpainted regions underneath** (jacket torso behind the Thompson, face behind eyes/mouth/helmet, wood buttstock behind hands/elbow, far leg behind near leg).
- **Add rounded anatomical joint caps** at shoulders, elbows, wrists, hips, knees, and ankles so limbs rotate without cracks.

| View | Total Parts | Exact Neutral Restack Match | Missing / Extra px | Key Parts |
| :--- | :---: | :---: | :---: | :--- |
| **Front 3/4** | **27 parts** | **`98.58%`** (`2840 / 2881`) | `1` / `4` | Helmet, Head, Brows, Eyes/Blinks, Neutral/Shout Mouths, Jacket Torso, Pelvis, Thompson SMG, L/R Upper Arms, Forearms, Hands, Thighs, Shins, Boots |
| **Side Profile** | **22 parts** | **`99.35%`** (`2609 / 2626`) | `3` / `1` | Helmet, Side Head, Brow/Eye/Blink, Neutral/Shout Mouth, Jacket Torso, Pelvis, Horizontal Thompson SMG, Near/Far Arms & Hands, Near/Far Thighs, Shins, Boots |

| Front 3/4 — 27-Part Audit Sheet | Side Profile — 22-Part Audit Sheet |
| :---: | :---: |
| ![Front 27-Part Audit](../assets/pixel_research/soldier_front_parts_audit.png) | ![Side 22-Part Audit](../assets/pixel_research/soldier_side_parts_audit.png) |

---

## 3. Pixel-Art Animation Research: Failure Modes & Kimodo vs. 8-Frame Pixel Walk

### 3.1 Four Failure Modes Caught on Naive Cutout FK

Our first quick animation test used a naive sine-wave FK loop. Watching the rendered MP4 immediately exposed four classic 2D pixel-rigging flaws:
1. **Inverted vertical bounce:** Using `bob = -2.4 * abs(sin)` lifted the character *up* at wide stride and dropped him *down* at passing — the exact opposite of human gait (lowest on Contact/Down, highest on Passing/Up).
2. **Detached/floating ankles:** Rotating boots independently without floor clamping made them float, skate, and detach from the trouser cuffs.
3. **Asymmetric leg clumping:** Swinging staggered drawn legs by equal `±θ` without centering hip sockets caused them to pile together on half the cycle and over-spread on the other half.
4. **Upper-body rotation crawl ("paper-doll shimmer"):** Rotating crisp horizontal/vertical pixel art (M1A1 Thompson barrel, helmet brim, belt pouches) by `±2°–4°` via RotSprite causes sub-pixel stair-stepping on every frame.

### 3.2 Engineering Fixes That Made Rigged Pixel Art Look Game-Ready

1. **Analytical 2-Bone Ground-Locked Leg IK:** Solve `Hip → Knee → Ankle` from explicit ground-clamped ankle targets (`y <= FLOOR_Y`), with hip sockets pulled inward (`±2.5 px`, hidden under the jacket) for symmetric side-profile strides.
2. **Bloused Shin Over Boot Collar:** Draw `Boot` *under* `Shin` (matching real GI trousers bloused over lace-up boots), keeping stance boots strictly `0°` flat on `FLOOR_Y` and applying gentle heel-strike (`-7°`) / toe-off (`+14°`) pitch only when lifting off.
3. **Zero-Shimmer Integer Upper Body + Contrapposto Follow-Through:** Blit the torso, head, helmet, and Thompson SMG at **`0°` exact integer pixels** (eliminating barrel/helmet crawl completely!), while bringing the upper body to life with:
   - True weighted vertical bob (**+2 px Down → 0 px Passing → -1 px Up**),
   - **1-frame delayed inertia lag** on the head, steel helmet, and Thompson SMG,
   - **Articulated near-arm contrapposto swing** (`±5°` shoulder / `∓3.5°` elbow counter-flex) with the Thompson locked cleanly to the moving trigger wrist!

### 3.3 Side-by-Side Comparison: Kimodo 3D Mocap (A) vs. 8-Frame Classic Pixel Walk (B)

We compared two animation drivers using the exact same side-profile rig and red floor reference line (`research/pixel_soldier_pipeline/side/compare_kimodo_vs_pixel8.py`):
- **A) Kimodo SOMA-77 3D Mocap + Ground-Locked 2-Bone IK (`15 FPS`):** Drives foot targets from Kimodo 3D joint positions with amplified hip bounce, 3D chest forward lean, and 3D shoulder-twist contrapposto.
- **B) Programmatic 8-Frame Classic Pixel Walk (`10 FPS`):** Authored around Richard Williams' 4 canonical gait keys (`Contact → Down → Passing → Up`, mirrored across both legs) with constant ground-speed stance travel and crisp contrapposto weight.

![Side-by-Side Comparison: Kimodo 3D Mocap vs 8-Frame Classic Pixel Walk](../assets/pixel_research/compare_kimodo_vs_pixel8_4x.gif)

![8-Frame Audit Sheet: Row 1 Kimodo vs Row 2 Pixel8](../assets/pixel_research/audit_compare_kimodo_vs_pixel8.png)

| Standalone A: Kimodo 3D Mocap + IK (`15 FPS`) | Standalone B: 8-Frame Classic Pixel Walk (`10 FPS`) |
| :---: | :---: |
| ![Kimodo Side Walk](../assets/pixel_research/soldier_side_kimodo_ik_4x.gif) | ![Pixel8 Side Walk](../assets/pixel_research/soldier_side_pixel8_4x.gif) |

**Research Conclusion:**
- **B (`8-Frame Classic Pixel Walk`) wins for core 2D arcade locomotion** (walk, run, idle): crisp `10 FPS` silhouettes, unmistakable Contact/Down/Passing/Up readability, rock-solid floor contact, and zero mocap stiffness.
- **A (`Kimodo 3D Mocap + Ground-Locked IK`) is strongest for non-looping / complex 3D actions** (stumbles, crouches, hit-reactions, sprint-to-stop, grenade throws, 360° turns), **provided** you amplify subtle mocap vertical hip bounce into readable `2–3 px` arcs and drive chest/shoulder/elbow contrapposto explicitly rather than freezing the upper body.

### 3.4 Combat Burst-Fire & Idle Animations (Front 3/4 & Side Profile)

| Front 3/4 Idle | Front 3/4 M1A1 Thompson 3-Round Burst | Side Profile M1A1 Thompson 3-Round Burst |
| :---: | :---: | :---: |
| ![Front Idle](../assets/pixel_research/soldier_front_idle_4x.gif) | ![Front Burst Fire](../assets/pixel_research/soldier_front_fire_burst_4x.gif) | ![Side Burst Fire](../assets/pixel_research/soldier_side_fire_burst_4x.gif) |

#### Front 3/4 Burst-Fire Keyframes
![Front Burst Keyframes](../assets/pixel_research/soldier_front_fire_keyframes.png)

#### Side Profile Burst-Fire Keyframes
![Side Burst Keyframes](../assets/pixel_research/soldier_side_fire_keyframes.png)

---

## 4. Reproducing These Experiments

```powershell
# 1. Benchmark pure-BF16 TaylorSeer-Lite sweep
python benchmarks/bench_taylorseer.py

# 2. Benchmark comfy_kitchen INT8 attention (--use-ck-attention) + presets
python benchmarks/bench_ck_int8_attn.py

# 3. Reproduce the Side-by-Side Kimodo vs. 8-Frame Pixel Walk comparison
python research/pixel_soldier_pipeline/side/compare_kimodo_vs_pixel8.py
```
