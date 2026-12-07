#!/usr/bin/env python3
"""
High-Resolution Individual Finger & Hand Cutout Rigging Pipeline (12 Articulated Layers).

Uses lossless flood-fill alpha extraction + Euclidean distance-transform palm isolation
+ morphological finger separation + PCA knuckle-axis splitting with circular MCP/PIP
joint-cap overlaps to split ANY open splayed 5-finger hand (left or right) into:

  - Thumb_Dist, Thumb_Prox     (CMC + IP joints)
  - Index_Dist, Index_Prox     (MCP + PIP joints)
  - Middle_Dist, Middle_Prox   (MCP + PIP joints)
  - Ring_Dist, Ring_Prox       (MCP + PIP joints)
  - Pinky_Dist, Pinky_Prox     (MCP + PIP joints)
  - Palm_Wrist                 (cleanly rounded knuckle sockets + cuff, zero finger ghosting)
  - Background

Saves all 12 RGBA PNGs, a lossless-verified 12-layer PSD, `preview_sheet.png`,
and `hand_skeleton.json` ready for Open-Hand <-> Clenched-Fist animation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

COMFY_ROOT = Path(os.environ.get("COMFY_ROOT", r"F:\ComfyUI-MingImage"))
if not COMFY_ROOT.exists():
    COMFY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(COMFY_ROOT / "scripts"))
import rig_character_default as rcd


def pad_to_square_white(im: Image.Image, size: int = 512) -> Image.Image:
    im = im.convert("RGB")
    s = max(im.width, im.height)
    out = Image.new("RGB", (s, s), (255, 255, 255))
    out.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return out.resize((size, size), Image.LANCZOS)


def flood_remove_white_bg(im: Image.Image, white_thresh: int = 238) -> np.ndarray:
    rgb = np.array(im.convert("RGB"), dtype=np.uint8)
    H, W = rgb.shape[:2]
    is_white = (rgb[..., 0] >= white_thresh) & (rgb[..., 1] >= white_thresh) & (rgb[..., 2] >= white_thresh)
    seed = np.zeros((H, W), dtype=bool)
    seed[0, :] = is_white[0, :]
    seed[-1, :] = is_white[-1, :]
    seed[:, 0] = is_white[:, 0]
    seed[:, -1] = is_white[:, -1]
    bg = ndimage.binary_propagation(seed, mask=is_white)
    bg_dil = ndimage.binary_dilation(bg, iterations=1)
    bright_edge = bg_dil & (~bg) & (rgb.min(axis=-1) >= 210)
    alpha = np.full((H, W), 255, dtype=np.uint8)
    alpha[bg] = 0
    alpha[bright_edge] = 90
    return np.concatenate([rgb, alpha[..., None]], axis=-1)


def make_disk(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy) <= (r * r)


def extract_palm_and_five_fingers(rgba: np.ndarray):
    """Find the exact palm core radius via distance transform and binary-opening search
    that cleanly yields 5 disconnected finger islands (works for both vertical palm-up
    and horizontal right-pointing side-profile hands)."""
    H, W = rgba.shape[:2]
    hand_mask = rgba[..., 3] > 30
    dist_map = ndimage.distance_transform_edt(hand_mask)
    r_max = float(dist_map.max())
    palm_peak_y, palm_peak_x = np.unravel_index(int(np.argmax(dist_map)), dist_map.shape)

    # Detect orientation from green cuff position (left cuff -> horizontal right-pointing; bottom cuff -> vertical up)
    r_ch, g_ch, b_ch = rgba[..., 0].astype(np.int32), rgba[..., 1].astype(np.int32), rgba[..., 2].astype(np.int32)
    cuff_mask = hand_mask & (g_ch > r_ch + 8) & (g_ch > b_ch + 4) & (g_ch < 135)
    is_horizontal = False
    if cuff_mask.any():
        cys, cxs = np.where(cuff_mask)
        if abs(float(cxs.mean()) - float(palm_peak_x)) > abs(float(cys.mean()) - float(palm_peak_y)):
            is_horizontal = True

    best_palm = None
    best_islands = None

    for frac in np.linspace(0.28, 0.65, 38):
        r = max(6, int(round(r_max * frac)))
        opened = ndimage.binary_opening(hand_mask, structure=make_disk(r))
        lbl_p, _ = ndimage.label(opened)
        palm_lbl = lbl_p[palm_peak_y, palm_peak_x]
        if palm_lbl == 0:
            continue
        palm_core = (lbl_p == palm_lbl)
        fingers_mask = hand_mask & (~palm_core)
        lbl_f, n_f = ndimage.label(fingers_mask)
        islands = []
        for idx in range(1, n_f + 1):
            m_i = (lbl_f == idx)
            area = int(m_i.sum())
            if area >= 320:
                ys, xs = np.where(m_i)
                cx_i, cy_i = float(xs.mean()), float(ys.mean())
                if is_horizontal:
                    # Reject wrist/cuff bits strictly to the left of palm peak
                    if cx_i > float(palm_peak_x) - r_max * 0.25:
                        islands.append((area, cx_i, cy_i, m_i))
                else:
                    if cy_i < float(palm_peak_y) + r_max * 0.65:
                        islands.append((area, cx_i, cy_i, m_i))
        if len(islands) == 5:
            best_palm = palm_core
            best_islands = islands
            break

    if best_islands is None:
        raise RuntimeError(f"Could not isolate 5 fingers from hand silhouette (r_max={r_max:.1f}, horiz={is_horizontal}).")

    if is_horizontal:
        # Sort top-to-bottom by Y centroid: Thumb (top), Index, Middle, Ring, Pinky (bottom)
        best_islands.sort(key=lambda it: it[2])
        thumb_on_top = best_islands[0][1] < best_islands[-1][1] or True
        ordered = [
            ("Thumb",  best_islands[0][3]),
            ("Index",  best_islands[1][3]),
            ("Middle", best_islands[2][3]),
            ("Ring",   best_islands[3][3]),
            ("Pinky",  best_islands[4][3]),
        ]
        thumb_on_right = False
    else:
        best_islands.sort(key=lambda it: it[1])
        thumb_on_right = best_islands[-1][2] > best_islands[0][2]
        if thumb_on_right:
            ordered = [
                ("Thumb",  best_islands[4][3]),
                ("Index",  best_islands[3][3]),
                ("Middle", best_islands[2][3]),
                ("Ring",   best_islands[1][3]),
                ("Pinky",  best_islands[0][3]),
            ]
        else:
            ordered = [
                ("Thumb",  best_islands[0][3]),
                ("Index",  best_islands[1][3]),
                ("Middle", best_islands[2][3]),
                ("Ring",   best_islands[3][3]),
                ("Pinky",  best_islands[4][3]),
            ]

    return best_palm, ordered, (float(palm_peak_x), float(palm_peak_y)), r_max, thumb_on_right, is_horizontal


def split_finger_with_caps(
    rgba: np.ndarray,
    finger_mask: np.ndarray,
    palm_mask: np.ndarray,
    palm_center: tuple[float, float],
    is_thumb: bool = False,
) -> tuple[Image.Image, Image.Image, dict]:
    """Extend a finger cleanly into the palm with a circular MCP knuckle cap,
    then split along its PCA axis into Proximal + Distal phalanx with a circular PIP knuckle cap."""
    H, W = rgba.shape[:2]
    hand_mask = rgba[..., 3] > 30
    ys, xs = np.where(finger_mask)
    pts = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    mean = pts.mean(axis=0)
    centered = pts - mean
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    u = eigvecs[:, int(np.argmax(eigvals))]

    # Orient u away from palm_center (base -> tip)
    pc = np.array(palm_center, dtype=np.float32)
    if float(np.dot(mean - pc, u)) < 0:
        u = -u

    proj = centered @ u
    p_lo = np.percentile(proj, 4)
    p_hi = np.percentile(proj, 96)
    base = pts[proj <= p_lo].mean(axis=0)
    tip = pts[proj >= p_hi].mean(axis=0)

    # Pull MCP base slightly inward into the palm by ~12% of finger width so rotation pivots cleanly inside the knuckle
    vec = tip - base
    length = max(1.0, float(np.linalg.norm(vec)))
    u = vec / length
    n_perp = np.array([-u[1], u[0]], dtype=np.float32)

    rel_b = pts - base
    near_b = np.abs(rel_b @ u) <= 10.0
    base_w = float((rel_b[near_b] @ n_perp).max() - (rel_b[near_b] @ n_perp).min()) if near_b.any() else 26.0
    mcp_r = max(10.0, base_w * (0.56 if is_thumb else 0.52))
    base = base - u * (mcp_r * 0.25)

    vec = tip - base
    length = max(1.0, float(np.linalg.norm(vec)))
    u = vec / length
    n_perp = np.array([-u[1], u[0]], dtype=np.float32)

    # Full finger mask includes circular MCP base cap (clamped to hand_mask so it never bleeds onto white bg)
    yy, xx = np.indices((H, W), dtype=np.float32)
    mcp_cap = (np.hypot(xx - base[0], yy - base[1]) <= mcp_r) & hand_mask
    full_fmask = finger_mask | mcp_cap

    # PIP knuckle split at 50% (52% for thumb) along base -> tip
    split_frac = 0.52 if is_thumb else 0.48
    knuckle = base + split_frac * vec
    rel_k = pts - knuckle
    near_k = np.abs(rel_k @ u) <= 8.0
    if near_k.any():
        k_w = float((rel_k[near_k] @ n_perp).max() - (rel_k[near_k] @ n_perp).min())
        knuckle = knuckle + n_perp * float((rel_k[near_k] @ n_perp).mean())
    else:
        k_w = base_w * 0.90
    pip_r = max(9.0, k_w * 0.52)

    dx = xx - knuckle[0]
    dy = yy - knuckle[1]
    s_along = dx * u[0] + dy * u[1]
    pip_cap = (np.hypot(dx, dy) <= pip_r) & full_fmask

    prox_arr = rgba.copy()
    prox_arr[~(full_fmask & ((s_along <= 0.0) | pip_cap))] = 0
    dist_arr = rgba.copy()
    dist_arr[~(full_fmask & ((s_along >= 0.0) | pip_cap))] = 0

    ang_deg = math.degrees(math.atan2(float(u[0]), float(-u[1])))
    meta = {
        "base": [round(float(base[0]), 2), round(float(base[1]), 2)],
        "knuckle": [round(float(knuckle[0]), 2), round(float(knuckle[1]), 2)],
        "tip": [round(float(tip[0]), 2), round(float(tip[1]), 2)],
        "length": round(length, 2),
        "width": round(base_w, 2),
        "angle_cw_from_up": round(ang_deg, 2),
    }
    return Image.fromarray(prox_arr, "RGBA"), Image.fromarray(dist_arr, "RGBA"), meta


def main() -> int:
    p = argparse.ArgumentParser(description="High-resolution 12-layer articulated hand/finger rigger.")
    p.add_argument("image", type=Path)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    W = H = args.size

    src_sq = pad_to_square_white(Image.open(args.image), size=W)
    rgba = flood_remove_white_bg(src_sq)
    palm_mask, ordered_digits, palm_center, r_max, thumb_on_right, is_horizontal = extract_palm_and_five_fingers(rgba)

    # Clean Palm_Wrist layer: palm core + crisp dark outline along the cut knuckle rim so palm stays finished when fingers curl
    hand_mask = rgba[..., 3] > 30
    palm_clean_mask = palm_mask.copy()
    yy, xx = np.indices((H, W), dtype=np.float32)
    if is_horizontal:
        palm_clean_mask |= (hand_mask & (xx <= palm_center[0] - r_max * 0.25))
    else:
        palm_clean_mask |= (hand_mask & (yy >= palm_center[1] + r_max * 0.35))
    palm_arr = rgba.copy()
    palm_arr[~palm_clean_mask] = 0
    if is_horizontal:
        cut_edge = palm_clean_mask & (~ndimage.binary_erosion(palm_clean_mask, iterations=2)) & (xx > palm_center[0])
    else:
        cut_edge = palm_clean_mask & (~ndimage.binary_erosion(palm_clean_mask, iterations=2)) & (yy < palm_center[1])
    palm_arr[cut_edge, :3] = (palm_arr[cut_edge, :3].astype(np.float32) * 0.25).astype(np.uint8)
    palm_im = Image.fromarray(palm_arr, "RGBA")

    finger_meta = {}
    final_layers: list[tuple[str, Image.Image]] = []

    for name, fmask in ordered_digits:
        prox, dist, meta = split_finger_with_caps(rgba, fmask, palm_clean_mask, palm_center, is_thumb=(name == "Thumb"))
        finger_meta[name] = meta
        final_layers.append((f"{name}_Dist", dist))
        final_layers.append((f"{name}_Prox", prox))

    final_layers.append(("Palm_Wrist", palm_im))
    bg_im = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    final_layers.append(("Background", bg_im))

    pys, pxs = np.where(palm_clean_mask)
    if is_horizontal:
        wrist_pivot = [round(float(pxs.min()) + 22.0, 2), round(float(pys.mean()), 2)]
    else:
        wrist_pivot = [round(float(pxs.mean()), 2), round(float(pys.max()) - 22.0, 2)]

    for old in out_dir.glob("L*.png"):
        old.unlink()
    for old in out_dir.glob("*.psd"):
        old.unlink()

    _, psd_out = rcd.export_cutout_rig_package(final_layers, out_dir, f"{stem}_hand", white_key=False)
    skeleton = {
        "canvas": [W, H],
        "orientation": "horizontal_right" if is_horizontal else "vertical_up",
        "thumb_on_right": thumb_on_right,
        "palm_center": [round(palm_center[0], 2), round(palm_center[1], 2)],
        "palm_radius": round(r_max, 2),
        "wrist_pivot": wrist_pivot,
        "fingers": finger_meta,
    }
    (out_dir / "hand_skeleton.json").write_text(json.dumps(skeleton, indent=2), encoding="utf-8")
    print(f"[HandRig] SUCCESS! {len(final_layers)} layers + {psd_out.name} + hand_skeleton.json saved to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
