#!/usr/bin/env python3
"""
Run Ming-Image-0.2-Design-Layer with our new **Ultra Fast TaylorSeer (~3.7x)** preset
(pure BF16 FBCache + damped 1st-order TaylorSeer + late CFG=1.0, zero INT8)
on the exact 1:1 pixel-snapped WWII American Soldier sprite (53x118), upscaled 7x
nearest-neighbor onto a 416x896 pure white canvas, then pixel-snap EVERY RGBA layer
back onto the exact 53x118 1:1 grid with strict palette lock!
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

LAB = Path(__file__).resolve().parent.parent
MING_OUT = LAB / "ming_layers"
MING_OUT.mkdir(parents=True, exist_ok=True)
COMFY_ROOT = Path(r"F:\ComfyUI-MingImage")
BASE_URL = "http://127.0.0.1:8188"
SPEED_PRESET = os.environ.get("MING_SPEED_PRESET", "Ultra Fast TaylorSeer (~3.7x)")

src_path = LAB / "assets" / "soldier_1x.png"
pal_meta = json.loads((LAB / "assets" / "palette.json").read_text())
PAL_HEX = pal_meta["colors"]
PAL = np.array([[int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)] for h in PAL_HEX], dtype=np.float32)

src_im = Image.open(src_path).convert("RGBA")
src_arr = np.array(src_im)
SW, SH = src_im.size  # 53 x 118
SCALE = 7             # 371 x 826 exact integer pixel blocks
CW, CH = 416, 896     # Clean multiples of 16
OX = (CW - SW * SCALE) // 2  # 22
OY = (CH - SH * SCALE) // 2  # 35

canvas = Image.new("RGBA", (CW, CH), (255, 255, 255, 255))
up = src_im.resize((SW * SCALE, SH * SCALE), Image.NEAREST)
canvas.alpha_composite(up, (OX, OY))
in_name = "pixel_ww2soldier_ming_input.png"
canvas.convert("RGB").save(COMFY_ROOT / "input" / in_name)
canvas.convert("RGB").save(MING_OUT / in_name)
print(f"Prepared {CW}x{CH} exact {SCALE}x nearest-neighbor Ming-Image input (offset {OX},{OY}) | Speed Preset: {SPEED_PRESET}", flush=True)

for _ in range(120):
    try:
        with urllib.request.urlopen(f"{BASE_URL}/system_stats", timeout=2) as r:
            if r.status == 200:
                print("ComfyUI ready on 127.0.0.1:8188!", flush=True)
                break
    except Exception:
        time.sleep(1)
else:
    raise RuntimeError("ComfyUI did not start within 120s")

def run_ming(img_name: str, prompt_text: str, n_layers: int, prefix: str, seed: int = 42) -> tuple[list[Path], float]:
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "ming_image_0.2_design_layer_yebisu_int8_bf16mix.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "ming_image_0.2_ling_mini_2.0_layer_yebisu_w4a8_mix.safetensors", "type": "lumina2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ming_image_vae_bf16.safetensors"}},
        "4": {"class_type": "LoadImage", "inputs": {"image": img_name}},
        "5": {"class_type": "ImageScale", "inputs": {"image": ["4", 0], "upscale_method": "nearest-exact", "width": CW, "height": CH, "crop": "disabled"}},
        "6": {"class_type": "ModelSamplingFlux", "inputs": {"model": ["1", 0], "max_shift": 1.15, "base_shift": 0.5, "width": CW, "height": CH}},
        "6b": {"class_type": "MingImageSpeedPreset", "inputs": {"model": ["6", 0], "preset": SPEED_PRESET}},
        "7": {"class_type": "TextEncodeMingImageEdit", "inputs": {"clip": ["2", 0], "images.image_1": ["5", 0], "vae": ["3", 0], "prompt": prompt_text}},
        "8": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["7", 0]}},
        "9": {"class_type": "EmptyQwenImageLayeredLatentImage", "inputs": {"width": CW, "height": CH, "layers": n_layers, "batch_size": 1}},
        "10": {"class_type": "KSampler", "inputs": {"model": ["6b", 0], "positive": ["7", 0], "negative": ["8", 0], "latent_image": ["9", 0], "seed": seed, "steps": 12, "cfg": 2.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "11": {"class_type": "LatentCutToBatch", "inputs": {"samples": ["10", 0], "dim": "t", "slice_size": 1}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": prefix}},
    }
    t0 = time.time()
    req = urllib.request.Request(f"{BASE_URL}/prompt", data=json.dumps({"prompt": wf}).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as r:
        pid = json.loads(r.read())["prompt_id"]
    print(f"Queued Ming-Image [{SPEED_PRESET}] {prefix} ({CW}x{CH}, {n_layers} layers) -> {pid}", flush=True)
    while True:
        time.sleep(1.5)
        with urllib.request.urlopen(f"{BASE_URL}/history/{pid}", timeout=5) as r:
            hist = json.loads(r.read())
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") != "success":
                raise RuntimeError(f"Ming-Image {prefix} failed: {st}")
            elapsed = time.time() - t0
            files = [COMFY_ROOT / "output" / im["filename"] for im in hist[pid]["outputs"]["13"]["images"]]
            print(f"Finished Ming-Image [{SPEED_PRESET}] {prefix} in {elapsed:.1f}s ({len(files)} files)", flush=True)
            return files, elapsed

# Stage 1: Full semantic decomposition with Ming-Image Ultra Fast TaylorSeer (~3.7x)
stage1_prompt = """Decompose this pixel-art WWII American soldier sprite into 9 layers with the following specifications:

Number of layers: 9
Layer 1: M1 Steel Helmet. Olive-drab WWII M1 steel helmet and brim on top of the head with crisp black outline.
Layer 2: Eyes and Eyebrows. Both dark pixel-art eyes, white sclera, and dark eyebrows on the face.
Layer 3: Mouth. Small serious horizontal mouth on the lower face.
Layer 4: Head Base. Warm peach skin face, ear, nose, chin, chinstrap, and neck with dark outline, excluding helmet, eyes, and mouth.
Layer 5: M1A1 Thompson Submachine Gun. The entire WWII Thompson submachine gun with brown wooden buttstock, dark gray steel receiver, barrel, vertical stick magazine, and wooden foregrip, excluding the soldier's hands.
Layer 6: Arms and Hands. Both olive-drab field jacket sleeves and peach skin hands gripping the Thompson gun, excluding the gun itself and the torso.
Layer 7: Field Jacket Torso and Belt. Olive-drab WWII M1943 field jacket torso, suspenders, khaki web belt and ammo pouches around the waist, completed behind the gun and arms, excluding the trousers and boots.
Layer 8: Trousers and Combat Boots. Baggy olive-drab combat trousers covering hips and both legs down to the brown lace-up leather combat boots at the bottom.
Layer 9: Background. Plain, solid pure white backdrop with no gradients, shadows, or markings."""

s1_files, s1_sec = run_ming(in_name, stage1_prompt, 9, "pixel_ww2soldier_ultra_s1", seed=42)

# Stage 2: Split Trousers and Combat Boots (s1_files[8]) into Viewer-Left Leg and Viewer-Right Leg!
legs_im = Image.open(s1_files[8]).convert("RGBA")
legs_white = Image.new("RGBA", (CW, CH), (255, 255, 255, 255))
legs_white.alpha_composite(legs_im)
legs_in_name = "pixel_ww2soldier_ultra_sub_legs.png"
legs_white.convert("RGB").save(COMFY_ROOT / "input" / legs_in_name)

legs_prompt = """Decompose this pixel-art trousers and combat boots sprite into 3 layers with the following specifications:

Number of layers: 3
Layer 1: Viewer-Left Combat Leg and Boot. The olive-drab trouser leg and brown lace-up combat boot on the viewer's left side with upper hip completed.
Layer 2: Viewer-Right Combat Leg and Boot. The olive-drab trouser leg and brown lace-up combat boot on the viewer's right side with upper hip completed.
Layer 3: Background. Plain, solid pure white backdrop."""

s2_legs, s2_sec = run_ming(legs_in_name, legs_prompt, 3, "pixel_ww2soldier_ultra_s2_legs", seed=42)

def pixel_snap_ming_layer(path: Path) -> np.ndarray:
    arr = np.array(Image.open(path).convert("RGBA"), dtype=np.float32)
    out = np.zeros((SH, SW, 4), dtype=np.uint8)
    w_rgb = np.array([2.2, 4.0, 3.0], dtype=np.float32)
    for iy in range(SH):
        y0 = OY + iy * SCALE + 1
        y1 = OY + (iy + 1) * SCALE - 1
        for ix in range(SW):
            x0 = OX + ix * SCALE + 1
            x1 = OX + (ix + 1) * SCALE - 1
            cell = arr[y0:y1, x0:x1]
            alpha_mean = float(cell[..., 3].mean())
            if alpha_mean >= 120.0:
                opaque_rgb = cell[cell[..., 3] >= 100.0, :3]
                if len(opaque_rgb) == 0:
                    opaque_rgb = cell[..., :3].reshape(-1, 3)
                med = np.median(opaque_rgb, axis=0)
                dist = ((PAL - med[None, :]) ** 2 * w_rgb[None, :]).sum(axis=-1)
                out[iy, ix, :3] = PAL[int(np.argmin(dist))].astype(np.uint8)
                out[iy, ix, 3] = 255
    return out

layer_names = [
    "00_Composite", "01_Helmet", "02_EyesBrows", "03_Mouth", "04_HeadBase",
    "05_ThompsonSMG", "06_ArmsHands", "07_JacketTorso", "08_TrousersBoots",
    "09_Background"
]

manifest = {
    "speed_preset": SPEED_PRESET,
    "stage1_seconds": round(s1_sec, 1),
    "stage2_seconds": round(s2_sec, 1),
    "stage1_raw": [str(p) for p in s1_files],
    "stage2_legs_raw": [str(p) for p in s2_legs],
    "snapped": {}
}

snapped_s1 = []
for lbl, fp in zip(layer_names, s1_files):
    sn = pixel_snap_ming_layer(fp)
    sp = MING_OUT / f"ming_snapped_{lbl}.png"
    Image.fromarray(sn, "RGBA").save(sp)
    manifest["snapped"][lbl] = str(sp)
    snapped_s1.append((lbl, fp, sn))
    print(f"  Ming Ultra snapped {lbl:20s}: {int((sn[..., 3] > 0).sum()):4d} px", flush=True)

for idx, llbl in [(1, "Leg_ViewerLeft"), (2, "Leg_ViewerRight")]:
    sn = pixel_snap_ming_layer(s2_legs[idx])
    sp = MING_OUT / f"ming_snapped_{llbl}.png"
    Image.fromarray(sn, "RGBA").save(sp)
    manifest["snapped"][llbl] = str(sp)
    print(f"  Ming Ultra snapped {llbl:20s}: {int((sn[..., 3] > 0).sum()):4d} px", flush=True)

(MING_OUT / "ming_manifest.json").write_text(json.dumps(manifest, indent=2))

def make_checker(w, h, cell=8):
    yy_c, xx_c = np.indices((h, w))
    g = ((xx_c // cell) + (yy_c // cell)) % 2
    return Image.fromarray(np.repeat(np.where(g[..., None] == 0, 232, 206).astype(np.uint8), 3, axis=2), mode="RGB")

restack = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
for idx in [8, 7, 4, 3, 2, 1, 5, 6]:
    restack.alpha_composite(Image.fromarray(snapped_s1[idx][2], "RGBA"))
restack.save(MING_OUT / "ming_snapped_restacked.png")

tiles = [("Orig 1x", src_arr), ("Ming Restack", np.array(restack))] + [
    (lbl, sn) for lbl, _, sn in snapped_s1[1:9]
] + [
    ("S2 Leg L", np.array(Image.open(MING_OUT / "ming_snapped_Leg_ViewerLeft.png"))),
    ("S2 Leg R", np.array(Image.open(MING_OUT / "ming_snapped_Leg_ViewerRight.png"))),
]

sc = 3
tw, th = SW * sc, SH * sc
cols, rows, pad, lh = 6, 2, 10, 22
sheet = Image.new("RGB", (cols * (tw + pad) + pad, rows * (th + lh + pad) + pad), (28, 30, 36))
draw = ImageDraw.Draw(sheet)
for i, (lbl, sn) in enumerate(tiles[:12]):
    r_i, c_i = divmod(i, cols)
    x, y = pad + c_i * (tw + pad), pad + r_i * (th + lh + pad)
    chk = make_checker(tw, th)
    up_i = Image.fromarray(sn, "RGBA").resize((tw, th), Image.NEAREST)
    chk.paste(up_i, (0, 0), up_i)
    sheet.paste(chk, (x, y))
    draw.text((x + 4, y + th + 4), lbl, fill=(240, 240, 240))

sheet.save(MING_OUT / "ming_snapped_layers_sheet.png")
print(f"Saved Ming-Image Ultra Fast sheet! Total Ming GPU time: {s1_sec + s2_sec:.1f}s (S1={s1_sec:.1f}s, S2={s2_sec:.1f}s)", flush=True)

# Release VRAM cleanly
try:
    req = urllib.request.Request(
        f"{BASE_URL}/free",
        data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10):
        print("Released ComfyUI VRAM via POST /free.", flush=True)
except Exception as exc:
    print(f"Note: POST /free skipped ({exc})", flush=True)
