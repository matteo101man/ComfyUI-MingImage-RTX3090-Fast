#!/usr/bin/env python3
"""
Exact 1:1 pixel-grid detection, inner-cell median sampling, flood-fill background removal,
and strict curated palette locking for the WWII American Soldier (M1 Thompson) sprite.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

LAB = Path(__file__).resolve().parent.parent
ASSETS = LAB / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

RAW_SRC = Path(r"C:\Users\Matteo\.gemini\antigravity\brain\d2b102c6-f4d2-4dc0-82ec-13ac2417f998\soldier_raw_v2_1798039302368.jpg")
RAW_DST = ASSETS / "soldier_raw.jpg"
if RAW_SRC.exists():
    shutil.copy2(RAW_SRC, RAW_DST)

im = Image.open(RAW_DST).convert("RGB")
im.save(ASSETS / "soldier_raw.png")
arr = np.array(im, dtype=np.float32)
H, W = arr.shape[:2]
print(f"Raw image size: {W} x {H}")

# 1. Detect character bounding box on pure white background
nonwhite = np.any(arr < 240.0, axis=2)
ys, xs = np.where(nonwhite)
y0, y1 = int(ys.min()), int(ys.max())
x0, x1 = int(xs.min()), int(xs.max())
print(f"Raw character bbox: x=[{x0}..{x1}] (w={x1-x0+1}), y=[{y0}..{y1}] (h={y1-y0+1})")

# 2. Sub-pixel gradient comb pitch detection
sub = arr[y0:y1+1, x0:x1+1]
gx = np.abs(np.diff(sub, axis=1)).mean(axis=(0, 2))
gy = np.abs(np.diff(sub, axis=0)).mean(axis=(1, 2))

def find_pitch_and_phase(g: np.ndarray, p_min=8.0, p_max=24.0):
    best_score = -1.0
    best_p, best_ph = 12.0, 0.0
    for p in np.linspace(p_min, p_max, 801):
        phases = np.linspace(0, p, 32, endpoint=False)
        for ph in phases:
            idx = np.round(np.arange(ph, len(g), p)).astype(int)
            idx = idx[(idx >= 0) & (idx < len(g))]
            if len(idx) < 5:
                continue
            sc = float(g[idx].mean())
            if sc > best_score:
                best_score = sc
                best_p = float(p)
                best_ph = float(ph)
    return best_p, best_ph, best_score

px, phx, scx = find_pitch_and_phase(gx, 8.0, 14.0)
py, phy, scy = find_pitch_and_phase(gy, 8.0, 14.0)
print(f"Detected pitch: px={px:.3f} (phase={phx:.2f}, score={scx:.2f}), py={py:.3f} (phase={phy:.2f}, score={scy:.2f})")

gw = int(round((x1 - x0 + 1) / px))
gh = int(round((y1 - y0 + 1) / py))
print(f"Estimated native character span: {gw} x {gh} px (Businessman ref = 41 x 114 px)")

pad_cells = 2
ox = x0 + phx - pad_cells * px
oy = y0 + phy - pad_cells * py
CW = gw + 2 * pad_cells
CH = gh + 2 * pad_cells

sampled = np.zeros((CH, CW, 3), dtype=np.float32)
for iy in range(CH):
    cy0 = oy + iy * py
    cy1 = oy + (iy + 1) * py
    r0 = max(0, int(round(cy0 + 0.25 * py)))
    r1 = min(H, max(r0 + 1, int(round(cy1 - 0.25 * py))))
    for ix in range(CW):
        cx0 = ox + ix * px
        cx1 = ox + (ix + 1) * px
        c0 = max(0, int(round(cx0 + 0.25 * px)))
        c1 = min(W, max(c0 + 1, int(round(cx1 - 0.25 * px))))
        cell = arr[r0:r1, c0:c1]
        sampled[iy, ix] = np.median(cell.reshape(-1, 3), axis=0)

# 3. Exterior flood-fill background removal (preserves white sclera!)
is_near_white = np.all(sampled >= 232.0, axis=2)
lbl, n = ndimage.label(is_near_white)
border_labels = set(np.unique(np.concatenate([
    lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]
])).tolist()) - {0}
bg_mask = np.isin(lbl, list(border_labels))

print("Interior near-white CCs (sclera vs enclosed BG holes):")
for cid in range(1, n + 1):
    if cid in border_labels:
        continue
    ys_c, xs_c = np.where(lbl == cid)
    print(f"  CC {cid}: n={len(ys_c):3d}, x=[{xs_c.min()}..{xs_c.max()}], y=[{ys_c.min()}..{ys_c.max()}]")

raw_1x = np.zeros((CH, CW, 4), dtype=np.uint8)
raw_1x[..., :3] = np.clip(np.round(sampled), 0, 255).astype(np.uint8)
raw_1x[..., 3] = np.where(bg_mask, 0, 255).astype(np.uint8)
Image.fromarray(raw_1x, "RGBA").save(ASSETS / "soldier_median_unquant_1x.png")

# Extract top natural quantized palette via Pillow FASTOCTREE on opaque pixels to inspect,
# and also build a crisp 24-color palette anchored with pure black & pure white.
op_rgb = raw_1x[raw_1x[..., 3] > 0, :3]
strip = Image.fromarray(op_rgb[None, :, :], mode="RGB")
q22 = strip.quantize(colors=24, method=Image.Quantize.FASTOCTREE)
pal_raw = q22.getpalette()[:24 * 3]
pal_list = [(0, 0, 0), (255, 255, 255)]
for i in range(24):
    c = (pal_raw[i*3], pal_raw[i*3+1], pal_raw[i*3+2])
    # Skip duplicates too close to pure black or pure white
    if sum(c) < 30 or min(c) > 240:
        continue
    if all(sum((c[k] - e[k])**2 for k in range(3)) > 140 for e in pal_list):
        pal_list.append(c)

pal_hex = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in pal_list]
print(f"Curated exact palette ({len(pal_hex)} colors): {pal_hex}")
PAL = np.array(pal_list, dtype=np.float32)

w_rgb = np.array([2.2, 4.0, 3.0], dtype=np.float32)
quant = np.zeros((CH, CW, 4), dtype=np.uint8)
for iy in range(CH):
    for ix in range(CW):
        if bg_mask[iy, ix]:
            continue
        c = sampled[iy, ix]
        d = ((PAL - c[None, :]) ** 2 * w_rgb[None, :]).sum(axis=-1)
        quant[iy, ix, :3] = PAL[int(np.argmin(d))].astype(np.uint8)
        quant[iy, ix, 3] = 255

# Trim tightly to 2px transparent margin
op = quant[..., 3] > 0
oy_q, ox_q = np.where(op)
qy0, qy1 = int(oy_q.min()), int(oy_q.max())
qx0, qx1 = int(ox_q.min()), int(ox_q.max())
final = np.zeros((qy1 - qy0 + 1 + 4, qx1 - qx0 + 1 + 4, 4), dtype=np.uint8)
final[2:2+(qy1-qy0+1), 2:2+(qx1-qx0+1)] = quant[qy0:qy1+1, qx0:qx1+1]
FH, FW = final.shape[:2]
print(f"Final snapped sprite 1x size: {FW} x {FH} (character span {qx1-qx0+1} x {qy1-qy0+1}, {len(pal_hex)} colors)")
Image.fromarray(final, "RGBA").save(ASSETS / "soldier_1x.png")
(ASSETS / "palette.json").write_text(json.dumps({"colors": pal_hex, "width": FW, "height": FH}, indent=2))

# Save 8x coordinate debug grid for surgical visual audit
S = 8
dbg = Image.new("RGBA", (FW*S + 40, FH*S + 40), (35, 38, 46, 255))
for yy in range(FH):
    for xx in range(FW):
        bg = (225, 228, 235, 255) if (xx + yy) % 2 == 0 else (205, 208, 215, 255)
        px_c = tuple(int(v) for v in final[yy, xx])
        col = px_c if px_c[3] > 0 else bg
        for dy in range(S):
            for dx in range(S):
                dbg.putpixel((24 + xx*S + dx, 24 + yy*S + dy), col)
draw = ImageDraw.Draw(dbg)
for xx in range(0, FW, 5):
    xpx = 24 + xx*S
    draw.line([(xpx, 24), (xpx, 24+FH*S)], fill=(255, 80, 80, 120), width=1)
    draw.text((xpx+1, 4), str(xx), fill=(255, 220, 120))
for yy in range(0, FH, 5):
    ypx = 24 + yy*S
    draw.line([(24, ypx), (24+FW*S, ypx)], fill=(255, 80, 80, 120), width=1)
    draw.text((2, ypx+1), str(yy), fill=(255, 220, 120))
dbg.convert("RGB").save(ASSETS / "debug_grid_8x.png")
print("Saved soldier_1x.png and debug_grid_8x.png!")
