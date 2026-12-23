#!/usr/bin/env python3
"""
Side-Profile 2D Articulated Cutout Rigging Pipeline for Ming-Image-0.2-Design-Layer.

Decomposes a strict 90-degree side-profile character (facing right) into fully
articulated RGBA layers with vector-aligned circular joint caps (shoulders, elbows,
wrists, hips, knees, ankles), saves a lossless-verified PSD, a preview contact sheet,
and `rig_skeleton.json` (measured bone pivots & rest angles for realistic walk cycles).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

COMFY_ROOT = Path(os.environ.get("COMFY_ROOT", r"F:\ComfyUI-MingImage"))
if not COMFY_ROOT.exists():
    COMFY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(COMFY_ROOT / "scripts"))
import rig_character_default as rcd

SIDE_STAGE1_PROMPT = """Decompose this side-profile character image into 11 layers with the following specifications:

Number of layers: 11
Layer 1: Hair. The dark spiky hair mass on top and back of the head with crisp outlines.
Layer 2: Eye and Eyebrow. The visible side-profile eye and eyebrow on the face.
Layer 3: Head and Neck. The side-profile head, ear, nose, mouth, jaw, and neck skin cleanly completed without hair or eye.
Layer 4: Near Arm and Hand. The foreground arm extending forward to the viewer's right (including sleeve and open hand), cleanly rounded at the shoulder.
Layer 5: Torso. The green turtleneck torso (collar, chest, back, waist) cleanly completed behind the foreground arm, without arms or legs.
Layer 6: Far Arm and Hand. The background arm extending backward to the viewer's left behind the torso (including sleeve and open hand).
Layer 7: Near Leg. The foreground black trouser leg stepping forward to the viewer's right, cleanly completed up to the hip and waist without the shoe.
Layer 8: Far Leg. The background black trouser leg stepping backward to the viewer's left, cleanly completed up to the hip and waist without the shoe.
Layer 9: Near Shoe. The foreground brown leather shoe at the bottom of the forward right leg.
Layer 10: Far Shoe. The background brown leather shoe at the bottom of the trailing left leg.
Layer 11: Background. Plain solid pure white backdrop behind the character."""

SIDE_STAGE2_ARM_PROMPT = """Decompose this single side-profile arm into 3 layers with the following specifications:

Number of layers: 3
Layer 1: Hand. Only the skin-colored open hand and fingers past the sleeve cuff, with a clean rounded wrist base.
Layer 2: Arm Sleeve. Only the green sweater sleeve from the rounded shoulder down to the wrist cuff, without the hand.
Layer 3: Background. Plain solid pure white backdrop."""


def pad_to_square_white(im: Image.Image) -> Image.Image:
    im = im.convert("RGB")
    s = max(im.width, im.height)
    out = Image.new("RGB", (s, s), (255, 255, 255))
    out.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return out


def mask_points(im: Image.Image, thresh: int = 20):
    arr = np.array(im.convert("RGBA"))
    mask = arr[..., 3] > thresh
    if not mask.any():
        return arr, mask, None, None
    ys, xs = np.where(mask)
    return arr, mask, xs.astype(np.float32), ys.astype(np.float32)


def limb_endpoints_pca(im: Image.Image, top_is_proximal: bool = True):
    """Find proximal (top) and distal (bottom) endpoints of an angled limb via PCA axis."""
    arr, mask, xs, ys = mask_points(im)
    if xs is None:
        return None, None, None, None
    pts = np.stack([xs, ys], axis=1)
    mean = pts.mean(axis=0)
    centered = pts - mean
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    u = eigvecs[:, int(np.argmax(eigvals))]  # major axis
    # Orient u from proximal (smaller y) to distal (larger y)
    if (u[1] < 0 and top_is_proximal) or (u[1] > 0 and not top_is_proximal):
        u = -u
    proj = centered @ u
    p_lo = np.percentile(proj, 6)
    p_hi = np.percentile(proj, 94)
    prox = pts[proj <= p_lo].mean(axis=0)
    dist = pts[proj >= p_hi].mean(axis=0)
    return prox, dist, u, np.array([-u[1], u[0]], dtype=np.float32)


def split_limb_along_axis(
    im: Image.Image,
    split_frac: float = 0.50,
    cap_mult: float = 0.52,
    min_cap: float = 12.0,
) -> tuple[Image.Image, Image.Image, tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Split an angled limb (arm sleeve or pant leg) perpendicular to its PCA axis with a circular joint cap.
    Returns: (upper_im, lower_im, prox_xy, joint_xy, dist_xy).
    """
    W, H = im.size
    arr, mask, xs, ys = mask_points(im)
    if xs is None:
        blank = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        return blank, blank, (W * 0.5, H * 0.4), (W * 0.5, H * 0.5), (W * 0.5, H * 0.6)

    prox, dist, _, _ = limb_endpoints_pca(im, top_is_proximal=True)
    vec = dist - prox
    length = float(np.linalg.norm(vec))
    u = vec / max(1.0, length)
    n_perp = np.array([-u[1], u[0]], dtype=np.float32)
    joint = prox + split_frac * vec

    pts = np.stack([xs, ys], axis=1) - joint
    proj_along = pts @ u
    proj_perp = pts @ n_perp
    near = np.abs(proj_along) <= 8.0
    if near.any():
        width = float(proj_perp[near].max() - proj_perp[near].min())
        cap_r = max(min_cap, width * cap_mult)
        joint = joint + n_perp * float(proj_perp[near].mean())
    else:
        cap_r = max(min_cap, length * 0.14)

    yy, xx = np.indices((H, W), dtype=np.float32)
    dx = xx - joint[0]
    dy = yy - joint[1]
    s_along = dx * u[0] + dy * u[1]
    cap = np.hypot(dx, dy) <= cap_r

    upper = arr.copy()
    upper[~((s_along <= 0.0) | cap)] = 0
    lower = arr.copy()
    lower[~((s_along >= 0.0) | cap)] = 0

    return (
        Image.fromarray(upper, "RGBA"),
        Image.fromarray(lower, "RGBA"),
        (float(prox[0]), float(prox[1])),
        (float(joint[0]), float(joint[1])),
        (float(dist[0]), float(dist[1])),
    )


def split_arm_color_fallback(arm_im: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Fallback wrist split using skin-vs-sleeve color + distal end when AI hand split is empty."""
    W, H = arm_im.size
    arr, mask, xs, ys = mask_points(arm_im)
    if xs is None:
        blank = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        return blank, blank
    prox, dist, _, _ = limb_endpoints_pca(arm_im, top_is_proximal=True)
    vec = dist - prox
    u = vec / max(1.0, float(np.linalg.norm(vec)))
    # Skin pixels: warm peach (R > G > B and R > 150) near distal 35% of arm
    r, g, b = arr[..., 0].astype(np.float32), arr[..., 1].astype(np.float32), arr[..., 2].astype(np.float32)
    yy, xx = np.indices((H, W), dtype=np.float32)
    s_norm = ((xx - prox[0]) * u[0] + (yy - prox[1]) * u[1]) / max(1.0, float(np.linalg.norm(vec)))
    skin = mask & (r > 145) & (r > g + 8) & (g > b + 6) & (s_norm > 0.62)
    if skin.sum() < 15:
        # Geometric 78% wrist split
        wr = prox + 0.78 * vec
    else:
        sy, sx = np.where(skin)
        pts_s = np.stack([sx, sy], axis=1)
        proj_s = (pts_s - prox) @ u
        wr_sel = proj_s <= np.percentile(proj_s, 12)
        wr = pts_s[wr_sel].mean(axis=0)
    dx, dy = xx - wr[0], yy - wr[1]
    s_along = dx * u[0] + dy * u[1]
    cap = np.hypot(dx, dy) <= 8.0
    sleeve = arr.copy()
    sleeve[~((s_along <= 0.0) | cap)] = 0
    hand = arr.copy()
    hand[~((s_along >= 0.0) | cap)] = 0
    return Image.fromarray(hand, "RGBA"), Image.fromarray(sleeve, "RGBA")


def build_side_pelvis_cap(near_leg: Image.Image, far_leg: Image.Image, torso: Image.Image) -> tuple[Image.Image, tuple[float, float]]:
    """Build a compact rounded hip/pelvis cap under the torso hem so stride angles never leave hip gaps."""
    W, H = near_leg.size
    comb = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    comb.alpha_composite(far_leg.convert("RGBA"))
    comb.alpha_composite(near_leg.convert("RGBA"))
    arr, mask, xs, ys = mask_points(comb)
    _, _, txs, tys = mask_points(torso)
    if xs is None:
        return Image.new("RGBA", (W, H), (0, 0, 0, 0)), (W * 0.5, H * 0.5)

    y_top = float(ys.min())
    y_bot = float(ys.max())
    pelvis_h = 0.24 * (y_bot - y_top)
    band = mask[int(y_top) : min(H, int(y_top + pelvis_h)), :]
    bxs = np.where(band.any(axis=0))[0]
    cx = float(bxs.mean()) if len(bxs) else (float(txs.mean()) if txs is not None else W * 0.5)
    cy = y_top + 0.50 * pelvis_h
    rx = max(24.0, (float(bxs.max() - bxs.min()) * 0.54) if len(bxs) else 34.0)
    ry = max(22.0, pelvis_h * 0.62)

    yy, xx = np.indices((H, W), dtype=np.float32)
    cap = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
    pel = arr.copy()
    pel[~((yy <= cy) | cap)] = 0
    return Image.fromarray(pel, "RGBA"), (cx, cy)


def main() -> int:
    p = argparse.ArgumentParser(description="Side-profile Ming-Image-0.2 cutout rigging pipeline.")
    p.add_argument("image", type=Path)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--speed", choices=["exact", "balanced", "turbo", "ultra"], default="turbo")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()

    rcd.ACTIVE_SPEED_MODE = args.speed
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    W = H = args.size

    src_sq = pad_to_square_white(Image.open(args.image))
    in_name = f"side_rig_in_{stem}.png"
    src_sq.save(COMFY_ROOT / "input" / in_name)

    temp_proc = rcd.ensure_comfy_server()
    try:
        s1_files = rcd.run_comfy_decompose(in_name, SIDE_STAGE1_PROMPT, 11, W, H, f"{stem}_side_s1", seed=args.seed, speed_mode=args.speed)
        s1 = [Image.open(f).convert("RGBA") for f in s1_files[1:]]

        hair_im, eye_im, head_im = s1[0], s1[1], s1[2]
        near_arm_im, torso_im, far_arm_im = s1[3], s1[4], s1[5]
        near_leg_im, far_leg_im = s1[6], s1[7]
        near_shoe_im, far_shoe_im, bg_im = s1[8], s1[9], s1[10]

        # Stage-2 AI wrist splits on Near Arm & Far Arm (with clean color/geometric fallback)
        arm_parts = {}
        for side_tag, arm_im in [("Near", near_arm_im), ("Far", far_arm_im)]:
            hand_im = sleeve_im = None
            if rcd.opaque_count(arm_im, 20) >= 60:
                sub_name = f"side_sub_{side_tag.lower()}_arm_{stem}.png"
                rcd.composite_on_white(arm_im, COMFY_ROOT / "input" / sub_name)
                a_files = rcd.run_comfy_decompose(sub_name, SIDE_STAGE2_ARM_PROMPT, 3, W, H, f"{stem}_s2_{side_tag.lower()}_arm", seed=args.seed, speed_mode=args.speed)
                h_ai = Image.open(a_files[1]).convert("RGBA")
                s_ai = Image.open(a_files[2]).convert("RGBA")
                if rcd.opaque_count(h_ai, 20) >= 35 and rcd.opaque_count(s_ai, 20) >= 80:
                    hand_im, sleeve_im = h_ai, s_ai
                else:
                    hand_im, sleeve_im = split_arm_color_fallback(arm_im)
            else:
                blank = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                hand_im, sleeve_im = blank, blank

            upper_arm, forearm, sh_p, el_p, wr_p = split_limb_along_axis(sleeve_im, split_frac=0.50, cap_mult=0.52, min_cap=10.0)
            # Refine wrist pivot at overlap between forearm and hand
            _, mf, _, _ = mask_points(forearm)
            _, mh, _, _ = mask_points(hand_im)
            ov = mf & mh
            if ov.sum() >= 6:
                oy, ox = np.where(ov)
                wr_p = (float(ox.mean()), float(oy.mean()))
            arm_parts[side_tag] = {
                "upper": upper_arm, "forearm": forearm, "hand": hand_im,
                "shoulder": sh_p, "elbow": el_p, "wrist": wr_p,
            }

        # Vector-aligned knee splits on Near Leg & Far Leg
        near_thigh, near_shin, hip_n, knee_n, ank_n = split_limb_along_axis(near_leg_im, split_frac=0.50, cap_mult=0.52, min_cap=14.0)
        far_thigh, far_shin, hip_f, knee_f, ank_f = split_limb_along_axis(far_leg_im, split_frac=0.50, cap_mult=0.52, min_cap=14.0)

        # If Stage-1 left a colored/brown shoe attached to Near_Shin while duplicating Far_Shoe into Near_Shoe,
        # cleanly separate the shoe from Near_Shin at the trouser cuff!
        _, _, ns_xs, ns_ys = mask_points(near_shoe_im)
        _, _, fs_xs, fs_ys = mask_points(far_shoe_im)
        if ns_xs is not None and fs_xs is not None and abs(float(ns_xs.mean()) - float(fs_xs.mean())) < 18.0:
            s_arr, s_mask, _, s_ys = mask_points(near_shin)
            if s_ys is not None:
                sr, sg, sb = s_arr[..., 0].astype(np.float32), s_arr[..., 1].astype(np.float32), s_arr[..., 2].astype(np.float32)
                yy_s, _ = np.indices(s_mask.shape, dtype=np.float32)
                y_lo_s, y_hi_s = float(s_ys.min()), float(s_ys.max())
                warm_shoe = s_mask & ((sr - sb) > 14.0) & (sr > 52.0) & (yy_s > y_lo_s + 0.65 * (y_hi_s - y_lo_s))
                if warm_shoe.sum() >= 60:
                    wy, wx = np.where(warm_shoe)
                    cut_y = float(np.percentile(wy, 6))
                    shin_clean = s_arr.copy()
                    shin_clean[(yy_s > cut_y + 3.0) | warm_shoe] = 0
                    shoe_clean = s_arr.copy()
                    shoe_clean[yy_s < cut_y - 4.0] = 0
                    near_shin = Image.fromarray(shin_clean, "RGBA")
                    near_shoe_im = Image.fromarray(shoe_clean, "RGBA")

        # Refine ankle pivots to the top-center overlap of each shoe
        for shoe_im, fallback_ank, is_near in [(near_shoe_im, ank_n, True), (far_shoe_im, ank_f, False)]:
            _, ms, sxs, sys_a = mask_points(shoe_im)
            if sxs is not None:
                top_band = sys_a <= np.percentile(sys_a, 22)
                ap = (float(sxs[top_band].mean()), float(sys_a[top_band].mean()) + 2.0)
                if is_near:
                    ank_n = ap
                else:
                    ank_f = ap

        pelvis_im, pelvis_p = build_side_pelvis_cap(near_leg_im, far_leg_im, torso_im)

        # Torso & head pivots
        _, _, txs, tys = mask_points(torso_im)
        torso_p = (float(txs.mean()), float(tys.max()) - 6.0) if txs is not None else pelvis_p
        _, _, hxs, hys = mask_points(head_im)
        head_p = (float(hxs.mean()) - 4.0, float(hys.max()) - 6.0) if hxs is not None else (torso_p[0], torso_p[1] - 120.0)
        _, _, hairxs, hairys = mask_points(hair_im)
        hair_p = (float(hairxs.mean()), float(hairys.max()) - 8.0) if hairxs is not None else (head_p[0], head_p[1] - 40.0)

        # Save all articulated layers in front-to-back PSD order
        final_layers = [
            ("Near_Hand", arm_parts["Near"]["hand"]),
            ("Near_Forearm", arm_parts["Near"]["forearm"]),
            ("Near_UpperArm", arm_parts["Near"]["upper"]),
            ("Hair", hair_im),
            ("Eye_Brow", eye_im),
            ("Head_Base", head_im),
            ("Torso", torso_im),
            ("Pelvis_Cap", pelvis_im),
            ("Near_Thigh", near_thigh),
            ("Near_Shin", near_shin),
            ("Near_Shoe", near_shoe_im),
            ("Far_Thigh", far_thigh),
            ("Far_Shin", far_shin),
            ("Far_Shoe", far_shoe_im),
            ("Far_Hand", arm_parts["Far"]["hand"]),
            ("Far_Forearm", arm_parts["Far"]["forearm"]),
            ("Far_UpperArm", arm_parts["Far"]["upper"]),
            ("Background", bg_im),
        ]
        final_layers = [(n, im) for n, im in final_layers if rcd.opaque_count(im, 15) >= 8]

        _, psd_out = rcd.export_cutout_rig_package(final_layers, out_dir, stem, white_key=False)

        # Compute exact rest angles (degrees from straight-down +Y vector, CCW positive in image? Use screen clockwise: atan2(-dx, dy))
        def rest_deg(a_xy, b_xy):
            dx = b_xy[0] - a_xy[0]
            dy = b_xy[1] - a_xy[1]
            # Screen CW rotation from straight-down (0, +1): positive CW moves limb LEFT (backward), negative CW moves limb RIGHT (forward)!
            return round(math.degrees(math.atan2(-dx, dy)), 2)

        # Ground baseline Y from lowest shoe pixel
        foot_ys = []
        for s_im in (near_shoe_im, far_shoe_im):
            _, _, _, sys_a = mask_points(s_im)
            if sys_a is not None:
                foot_ys.append(float(sys_a.max()))
        foot_y = max(foot_ys) if foot_ys else float(H - 20)

        skeleton = {
            "canvas": [W, H],
            "facing": "right",
            "foot_y": round(foot_y, 2),
            "pivots": {
                "pelvis": [round(pelvis_p[0], 2), round(pelvis_p[1], 2)],
                "torso": [round(torso_p[0], 2), round(torso_p[1], 2)],
                "head": [round(head_p[0], 2), round(head_p[1], 2)],
                "hair": [round(hair_p[0], 2), round(hair_p[1], 2)],
                "sh_near": [round(arm_parts["Near"]["shoulder"][0], 2), round(arm_parts["Near"]["shoulder"][1], 2)],
                "el_near": [round(arm_parts["Near"]["elbow"][0], 2), round(arm_parts["Near"]["elbow"][1], 2)],
                "wr_near": [round(arm_parts["Near"]["wrist"][0], 2), round(arm_parts["Near"]["wrist"][1], 2)],
                "sh_far": [round(arm_parts["Far"]["shoulder"][0], 2), round(arm_parts["Far"]["shoulder"][1], 2)],
                "el_far": [round(arm_parts["Far"]["elbow"][0], 2), round(arm_parts["Far"]["elbow"][1], 2)],
                "wr_far": [round(arm_parts["Far"]["wrist"][0], 2), round(arm_parts["Far"]["wrist"][1], 2)],
                "hip_near": [round(hip_n[0], 2), round(hip_n[1], 2)],
                "knee_near": [round(knee_n[0], 2), round(knee_n[1], 2)],
                "ank_near": [round(ank_n[0], 2), round(ank_n[1], 2)],
                "hip_far": [round(hip_f[0], 2), round(hip_f[1], 2)],
                "knee_far": [round(knee_f[0], 2), round(knee_f[1], 2)],
                "ank_far": [round(ank_f[0], 2), round(ank_f[1], 2)],
            },
            "rest_angles_cw_from_down": {
                "uarm_near": rest_deg(arm_parts["Near"]["shoulder"], arm_parts["Near"]["elbow"]),
                "farm_near": rest_deg(arm_parts["Near"]["elbow"], arm_parts["Near"]["wrist"]),
                "uarm_far": rest_deg(arm_parts["Far"]["shoulder"], arm_parts["Far"]["elbow"]),
                "farm_far": rest_deg(arm_parts["Far"]["elbow"], arm_parts["Far"]["wrist"]),
                "thigh_near": rest_deg(hip_n, knee_n),
                "shin_near": rest_deg(knee_n, ank_n),
                "thigh_far": rest_deg(hip_f, knee_f),
                "shin_far": rest_deg(knee_f, ank_f),
            },
        }
        (out_dir / "rig_skeleton.json").write_text(json.dumps(skeleton, indent=2), encoding="utf-8")
        print(f"[SideRig] SUCCESS! {len(final_layers)} layers + rig_skeleton.json saved to {out_dir}", flush=True)
        print(f"[SideRig] Rest angles (CW from down): {skeleton['rest_angles_cw_from_down']}", flush=True)
        return 0
    finally:
        if temp_proc is not None:
            print("[SideRig] Shutting down temporary ComfyUI server...", flush=True)
            temp_proc.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
