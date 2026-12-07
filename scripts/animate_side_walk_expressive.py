#!/usr/bin/env python3
"""
Unified Expressive 2D Cutout Animator: Realistic Side-Profile Walk + Mouth Phonemes + Articulated Fist Clench/Release.

Combines all three rigs directly onto the walking character:
  1. 18-layer side-profile body rig (`rig_side_profile.py`) driven by C2 8-phase
     biomechanical walk splines + exact ground-contact pelvis solver
  2. 7-viseme side-profile mouth phoneme head (`rig_mouth_phonemes.py`) mounted
     seamlessly onto the live `M_head` bone (tucked cleanly into the turtleneck collar)
  3. 12-layer individual-finger articulated hand (`rig_hand_fingers.py`) rendered
     live at each frame's finger-curl state and mounted directly onto the live
     `wr_near` and `wr_far` wrist joints (tucked cleanly inside the green sleeve cuffs)

Outputs:
  - `man_walk_talk_fist_8frames.png` (8-frame full-body inspection sheet)
  - `man_walk_talk_fist.gif` (seamless 30 FPS looping GIF)
  - `man_walk_talk_fist.mp4` (60 FPS H.264 MP4 when PyAV is installed)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.interpolate import CubicSpline


def mat_translate(tx: float, ty: float) -> np.ndarray:
    return np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float64)


def mat_rotate_deg(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def mat_scale(sx: float, sy: float) -> np.ndarray:
    return np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def mat_pivot(px: float, py: float, deg: float = 0.0, sx: float = 1.0, sy: float = 1.0, tx: float = 0.0, ty: float = 0.0) -> np.ndarray:
    return (
        mat_translate(px + tx, py + ty)
        @ mat_rotate_deg(deg)
        @ mat_scale(sx, sy)
        @ mat_translate(-px, -py)
    )


def apply_pt(M: np.ndarray, pt: list[float] | tuple[float, float]) -> tuple[float, float]:
    v = M @ np.array([pt[0], pt[1], 1.0], dtype=np.float64)
    return float(v[0]), float(v[1])


def warp_rgba_affine(arr: np.ndarray, M_forward: np.ndarray, out_size: tuple[int, int]) -> np.ndarray:
    W, H = out_size
    M_inv = np.linalg.inv(M_forward)
    coeffs = (M_inv[0, 0], M_inv[0, 1], M_inv[0, 2], M_inv[1, 0], M_inv[1, 1], M_inv[1, 2])
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")
    warped = im.transform((W, H), Image.AFFINE, coeffs, resample=Image.BICUBIC)
    return np.array(warped, dtype=np.float32)


def alpha_over_rgba(dst: np.ndarray, src: np.ndarray, shade: float = 1.0) -> None:
    """Porter-Duff source-over compositing on float32 RGBA buffers [0..255]."""
    sa = np.clip(src[..., 3:4] / 255.0, 0.0, 1.0)
    da = np.clip(dst[..., 3:4] / 255.0, 0.0, 1.0)
    oa = sa + da * (1.0 - sa)
    srgb = np.clip(src[..., :3] * shade, 0.0, 255.0)
    orgb = (srgb * sa + dst[..., :3] * da * (1.0 - sa)) / np.maximum(oa, 1e-6)
    dst[..., :3] = orgb
    dst[..., 3:4] = oa * 255.0


def composite_layer(canvas_rgb: np.ndarray, layer_rgba: np.ndarray) -> None:
    a = np.clip(layer_rgba[..., 3:4] / 255.0, 0.0, 1.0)
    canvas_rgb[:] = layer_rgba[..., :3] * a + canvas_rgb * (1.0 - a)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def digit_curl_env(t: float, c0: float, c1: float, o0: float, o1: float) -> float:
    if t < o0:
        return smoothstep(c0, c1, t)
    return 1.0 - smoothstep(o0, o1, t)


def make_periodic_spline(vals_8: list[float]) -> CubicSpline:
    t = np.linspace(0.0, 1.0, 9)
    y = np.array(vals_8 + [vals_8[0]], dtype=np.float64)
    return CubicSpline(t, y, bc_type="periodic")


# Canonical 8-phase human walk cycle curves (screen CW deg from straight down)
THIGH_SPLINE = make_periodic_spline([-22.0, -14.0,  0.0, +15.0, +21.0,  +6.0, -13.0, -25.0])
KNEE_FLEX_SPLINE = make_periodic_spline([ 4.0,  15.0,  5.0,  10.0,  34.0,  50.0,  42.0,  12.0])
ANKLE_SPLINE = make_periodic_spline([-11.0,   1.0,  0.0,  11.0,  20.0,   9.0,  -3.0, -10.0])

# Opposite arm swing (expressive confident walk: near arm lifts slightly forward during fist clench!)
ARM_SWING_SPLINE = make_periodic_spline([+15.0, +16.0,  +3.0, -13.0, -23.0, -20.0,  -5.0,  +9.0])
ELBOW_FLEX_SPLINE = make_periodic_spline([14.0,  13.0,  18.0,  28.0,  36.0,  32.0,  22.0,  16.0])
WRIST_LAG_SPLINE = make_periodic_spline([ +4.0,  +6.0,  +2.0,  -4.0,  -6.0,  -4.0,  -1.0,  +3.0])

# Synchronized phoneme speech timeline over normalized loop time t_loop in [0, 1)
# Speaking while walking: "READY TO MOVE OUT! FORM A FIST!"
SPEECH_CUES_NORM = [
    (0.00, "closed"),
    (0.05, "pucker"),
    (0.10, "wide"),
    (0.16, "tongue"),
    (0.21, "wide"),
    (0.27, "open"),
    (0.34, "bite"),
    (0.40, "pucker"),
    (0.46, "tongue"),
    (0.51, "closed"),
    (0.56, "closed_blink"),
    (0.61, "closed"),
    (0.66, "bite"),
    (0.72, "open"),
    (0.78, "pucker"),
    (0.83, "closed"),
    (0.88, "wide"),
    (0.93, "tongue"),
    (0.97, "closed"),
]


def shoe_sole_points(shoe_arr: np.ndarray) -> list[tuple[float, float]]:
    mask = shoe_arr[..., 3] > 30
    if not mask.any():
        return [(256.0, 480.0)]
    ys, xs = np.where(mask)
    x_min, x_max = int(xs.min()), int(xs.max())
    pts = []
    for frac in (0.12, 0.35, 0.65, 0.88):
        xc = x_min + int(frac * (x_max - x_min))
        col = np.where(mask[:, max(0, xc - 2) : min(shoe_arr.shape[1], xc + 3)])[0]
        if len(col):
            pts.append((float(xc), float(col.max())))
    return pts if pts else [(float(xs.mean()), float(ys.max()))]


def strip_green_collar_from_viseme(im: Image.Image) -> np.ndarray:
    """Remove the green turtleneck collar from a viseme head so it tucks seamlessly into the body Torso collar."""
    arr = np.array(im.convert("RGBA"), dtype=np.uint8)
    m = arr[..., 3] > 20
    r, g, b = arr[..., 0].astype(np.int32), arr[..., 1].astype(np.int32), arr[..., 2].astype(np.int32)
    green = m & (g > r + 8) & (g > b + 4) & (g < 130)
    if green.any():
        # Dilate green collar slightly to catch its black outline border cleanly
        collar = ndimage.binary_dilation(green, iterations=4)
        # Also remove anything strictly below the collar top line
        gys, _ = np.where(green)
        y_col_min = int(np.percentile(gys, 8))
        arr[collar, 3] = 0
        # Keep neck slightly down to y_col_min + 12 so it tucks cleanly behind body collar
        arr[y_col_min + 12 :, :, 3] = 0
    return arr.astype(np.float32)


def strip_green_cuff_from_palm(im: Image.Image, is_horizontal: bool = False) -> tuple[np.ndarray, float]:
    """Remove the green cuff from Palm_Wrist so the skin wrist tucks cleanly into the body sleeve cuff."""
    arr = np.array(im.convert("RGBA"), dtype=np.uint8)
    m = arr[..., 3] > 20
    r, g, b = arr[..., 0].astype(np.int32), arr[..., 1].astype(np.int32), arr[..., 2].astype(np.int32)
    green = m & (g > r + 8) & (g > b + 4) & (g < 135)
    cuff_pos = 128.0 if is_horizontal else 420.0
    if green.any():
        gys, gxs = np.where(green)
        collar = ndimage.binary_dilation(green, iterations=3)
        arr[collar, 3] = 0
        if is_horizontal:
            cuff_pos = float(np.percentile(gxs, 95))
            arr[:, : max(0, int(cuff_pos) - 4), 3] = 0
        else:
            cuff_pos = float(np.percentile(gys, 5))
            arr[int(cuff_pos) + 4 :, :, 3] = 0
    return arr.astype(np.float32), cuff_pos


def make_studio_floor_bg(W: int, H: int, ground_y: float, scroll_x: float, shadow_cx: float, shadow_rx: float) -> np.ndarray:
    yy, xx = np.indices((H, W), dtype=np.float32)
    r = np.hypot((xx - W * 0.5) / (W * 0.72), (yy - H * 0.42) / (H * 0.72))
    bg = np.clip(252.0 - 14.0 * (r ** 2), 232.0, 252.0)
    canvas = np.stack([bg, bg, np.clip(bg + 3.0, 0, 255)], axis=-1)

    floor_mask = yy >= ground_y
    canvas[floor_mask, 0] -= 9.0
    canvas[floor_mask, 1] -= 8.0
    canvas[floor_mask, 2] -= 5.0

    line_mask = (yy >= ground_y - 0.8) & (yy <= ground_y + 1.2)
    canvas[line_mask] = np.array([185.0, 190.0, 200.0], dtype=np.float32)

    spacing = 72.0
    for k in range(-2, int(W / spacing) + 3):
        tx = k * spacing - (scroll_x % spacing)
        if 8 <= tx <= W - 8:
            tick = (yy >= ground_y + 2.0) & (yy <= ground_y + 10.0) & (np.abs(xx - tx) <= 1.2)
            canvas[tick] = np.array([196.0, 201.0, 210.0], dtype=np.float32)

    sh = np.exp(-(((xx - shadow_cx) / max(32.0, shadow_rx)) ** 2 + ((yy - (ground_y + 2.0)) / 7.5) ** 2) * 2.2)
    canvas -= sh[..., None] * 34.0
    return np.clip(canvas, 0.0, 255.0)


class ArticulatedHandRenderer:
    """Fast 256x256 renderer for a 12-layer articulated hand (supports horizontal side-profile & vertical palm-up)."""

    def __init__(self, hand_dir: Path, work_size: int = 256):
        sk = json.loads((hand_dir / "hand_skeleton.json").read_text(encoding="utf-8"))
        orig_w = float(sk["canvas"][0])
        self.s = work_size / orig_w
        self.W = self.H = work_size
        self.is_horiz = (sk.get("orientation") == "horizontal_right")
        self.thumb_on_right = bool(sk.get("thumb_on_right", False))
        self.sign = 1.0 if self.thumb_on_right else -1.0

        self.fmeta = {}
        for k, fm in sk["fingers"].items():
            self.fmeta[k] = {
                "base": [fm["base"][0] * self.s, fm["base"][1] * self.s],
                "knuckle": [fm["knuckle"][0] * self.s, fm["knuckle"][1] * self.s],
                "tip": [fm["tip"][0] * self.s, fm["tip"][1] * self.s],
                "angle_cw_from_up": fm["angle_cw_from_up"],
            }

        self.layers = {}
        for p in sorted(hand_dir.glob("L*.png")):
            name = p.stem[4:]
            im = Image.open(p).convert("RGBA")
            if name == "Palm_Wrist":
                arr_full, cuff_pos = strip_green_cuff_from_palm(im, is_horizontal=self.is_horiz)
                im_clean = Image.fromarray(np.clip(arr_full, 0, 255).astype(np.uint8), "RGBA").resize((work_size, work_size), Image.LANCZOS)
                self.layers[name] = np.array(im_clean, dtype=np.float32)
                if self.is_horiz:
                    self.wrist_anchor = ((cuff_pos + 6.0) * self.s, float(sk["wrist_pivot"][1]) * self.s)
                else:
                    self.wrist_anchor = (float(sk["wrist_pivot"][0]) * self.s, (cuff_pos - 6.0) * self.s)
            else:
                self.layers[name] = np.array(im.resize((work_size, work_size), Image.LANCZOS), dtype=np.float32)

        self.timings = {
            "Pinky":  (0.10, 0.34, 0.66, 0.88),
            "Ring":   (0.13, 0.37, 0.63, 0.85),
            "Middle": (0.16, 0.40, 0.60, 0.82),
            "Index":  (0.19, 0.43, 0.57, 0.79),
            "Thumb":  (0.28, 0.48, 0.53, 0.70),
        }

    def render_rgba(self, t_fist: float) -> np.ndarray:
        W, H, s = self.W, self.H, self.s
        curls = {k: digit_curl_env(t_fist, *self.timings[k]) for k in self.timings}
        avg_c = 0.25 * (curls["Index"] + curls["Middle"] + curls["Ring"] + curls["Pinky"])

        buf = np.zeros((H, W, 4), dtype=np.float32)
        palm_sx = 1.0 - (0.04 * avg_c if self.is_horiz else 0.045 * avg_c)
        palm_sy = 1.0 - (0.05 * avg_c if self.is_horiz else 0.025 * avg_c)
        M_palm = mat_pivot(*self.wrist_anchor, sx=palm_sx, sy=palm_sy)
        alpha_over_rgba(buf, warp_rgba_affine(self.layers["Palm_Wrist"], M_palm, (W, H)))

        if self.is_horiz:
            # Horizontal right-pointing side-profile hand: fingers point along +X (ang ~ 90 deg CW from UP)
            # Curling pulls fingers tightly inward along -X and packs Y cleanly together into a compact side fist!
            inward_dy = {"Index": +10.0 * s, "Middle": +2.0 * s, "Ring": -8.0 * s, "Pinky": -20.0 * s}
            settle_dx = {"Index": -10.0 * s, "Middle": -14.0 * s, "Ring": -10.0 * s, "Pinky": +2.0 * s}
            for fname in ["Pinky", "Ring", "Middle", "Index"]:
                c = curls[fname]
                fm = self.fmeta[fname]
                base, knuckle, ang = fm["base"], fm["knuckle"], fm["angle_cw_from_up"]
                # Align finger to local -Y (pointing UP) via -ang, apply axial curl, rotate back!
                adduct_deg = (90.0 - ang) * 0.85 * smoothstep(0.0, 0.75, c)
                tx = settle_dx[fname] * smoothstep(0.0, 0.85, c)
                ty = inward_dy[fname] * smoothstep(0.0, 0.85, c)
                prox_sy = 1.0 - 0.58 * smoothstep(0.0, 0.85, c)
                M_to_local = mat_rotate_deg(-ang) @ mat_translate(-base[0], -base[1])
                M_prox = (
                    M_palm
                    @ mat_translate(base[0] + tx, base[1] + ty)
                    @ mat_rotate_deg(ang + adduct_deg)
                    @ mat_scale(1.0 + 0.05 * c, prox_sy)
                    @ M_to_local
                )
                kn_live = apply_pt(M_prox, knuckle)
                theta_fold = math.pi * 0.88 * smoothstep(0.05, 1.0, c)
                cos_f = math.cos(theta_fold)
                dist_sy = (0.22 if cos_f >= 0 else -0.22) if abs(cos_f) < 0.22 else cos_f * (0.95 if cos_f > 0 else 0.86)
                kn_tx = -12.0 * s * smoothstep(0.45, 1.0, c)

                M_dist_local = mat_rotate_deg(-ang) @ mat_translate(-knuckle[0], -knuckle[1])
                M_dist = (
                    mat_translate(kn_live[0] + kn_tx, kn_live[1])
                    @ mat_rotate_deg(ang + adduct_deg)
                    @ mat_scale((1.0 + 0.06 * smoothstep(0.35, 1.0, c)) * palm_sx, dist_sy * palm_sy)
                    @ M_dist_local
                )
                alpha_over_rgba(buf, warp_rgba_affine(self.layers[f"{fname}_Prox"], M_prox, (W, H)), shade=0.95 if c >= 0.45 else 1.0)
                alpha_over_rgba(buf, warp_rgba_affine(self.layers[f"{fname}_Dist"], M_dist, (W, H)), shade=1.0 - 0.12 * smoothstep(0.4, 1.0, c))

            # Thumb on TOP sweeps CLOCKWISE (+deg downward) across the front of curled Index & Middle fingers!
            ct = curls["Thumb"]
            tm = self.fmeta["Thumb"]
            t_base, t_kn, t_ang = tm["base"], tm["knuckle"], tm["angle_cw_from_up"]
            t_cmc_rot = +96.0 * smoothstep(0.0, 1.0, ct)
            t_tx = +14.0 * s * smoothstep(0.0, 1.0, ct)
            t_ty = +14.0 * s * smoothstep(0.0, 1.0, ct)
            M_t_local = mat_rotate_deg(-t_ang) @ mat_translate(-t_base[0], -t_base[1])
            M_t_prox = (
                M_palm
                @ mat_translate(t_base[0] + t_tx, t_base[1] + t_ty)
                @ mat_rotate_deg(t_ang + t_cmc_rot)
                @ mat_scale(1.0, 1.0 - 0.10 * ct)
                @ M_t_local
            )
            M_t_dist = M_t_prox @ mat_pivot(*t_kn, deg=+30.0 * smoothstep(0.15, 1.0, ct))
            alpha_over_rgba(buf, warp_rgba_affine(self.layers["Thumb_Prox"], M_t_prox, (W, H)))
            alpha_over_rgba(buf, warp_rgba_affine(self.layers["Thumb_Dist"], M_t_dist, (W, H)))
            return buf

        # Vertical palm-up fallback
        inward_dx = {"Pinky": +30.0 * s * self.sign, "Ring": +14.0 * s * self.sign, "Middle": +2.0 * s * self.sign, "Index": -12.0 * s * self.sign}
        settle_dy = {"Pinky": -16.0 * s, "Ring": +6.0 * s, "Middle": +14.0 * s, "Index": +8.0 * s}
        for fname in ["Pinky", "Ring", "Middle", "Index"]:
            c = curls[fname]
            fm = self.fmeta[fname]
            base, knuckle, ang = fm["base"], fm["knuckle"], fm["angle_cw_from_up"]
            adduct_deg = -ang * 0.88 * smoothstep(0.0, 0.75, c)
            M_to_local = mat_rotate_deg(-ang) @ mat_translate(-base[0], -base[1])
            M_prox = (
                M_palm
                @ mat_translate(base[0] + inward_dx[fname] * smoothstep(0.0, 0.85, c), base[1] + settle_dy[fname] * smoothstep(0.0, 0.85, c))
                @ mat_rotate_deg(ang + adduct_deg)
                @ mat_scale(1.0 + 0.04 * c, 1.0 - 0.56 * smoothstep(0.0, 0.85, c))
                @ M_to_local
            )
            kn_live = apply_pt(M_prox, knuckle)
            theta_fold = math.pi * 0.86 * smoothstep(0.05, 1.0, c)
            cos_f = math.cos(theta_fold)
            dist_sy = (0.22 if cos_f >= 0 else -0.22) if abs(cos_f) < 0.22 else cos_f * (0.95 if cos_f > 0 else 0.90)
            M_dist_local = mat_rotate_deg(-ang) @ mat_translate(-knuckle[0], -knuckle[1])
            M_dist = (
                mat_translate(kn_live[0], kn_live[1] + 14.0 * s * smoothstep(0.45, 1.0, c))
                @ mat_rotate_deg(ang + adduct_deg)
                @ mat_scale((1.0 + 0.06 * smoothstep(0.35, 1.0, c)) * palm_sx, dist_sy * palm_sy)
                @ M_dist_local
            )
            alpha_over_rgba(buf, warp_rgba_affine(self.layers[f"{fname}_Prox"], M_prox, (W, H)), shade=0.95 if c >= 0.45 else 1.0)
            alpha_over_rgba(buf, warp_rgba_affine(self.layers[f"{fname}_Dist"], M_dist, (W, H)), shade=1.0 - 0.10 * smoothstep(0.4, 1.0, c))
        ct = curls["Thumb"]
        tm = self.fmeta["Thumb"]
        t_base, t_kn, t_ang = tm["base"], tm["knuckle"], tm["angle_cw_from_up"]
        M_t_local = mat_rotate_deg(-t_ang) @ mat_translate(-t_base[0], -t_base[1])
        M_t_prox = M_palm @ mat_translate(t_base[0] - 14.0 * s * self.sign * ct, t_base[1] - 14.0 * s * ct) @ mat_rotate_deg(t_ang - 102.0 * self.sign * ct) @ mat_scale(1.0, 1.0 - 0.10 * ct) @ M_t_local
        M_t_dist = M_t_prox @ mat_pivot(*t_kn, deg=-32.0 * self.sign * smoothstep(0.15, 1.0, ct))
        alpha_over_rgba(buf, warp_rgba_affine(self.layers["Thumb_Prox"], M_t_prox, (W, H)))
        alpha_over_rgba(buf, warp_rgba_affine(self.layers["Thumb_Dist"], M_t_dist, (W, H)))
        return buf


def main() -> int:
    p = argparse.ArgumentParser(description="Unified walk + mouth phonemes + articulated fist animation.")
    p.add_argument("--body-dir", type=Path, default=Path(r"F:\ComfyUI-MingImage\output\spiky_man_side_rig"))
    p.add_argument("--mouth-dir", type=Path, default=Path(r"F:\ComfyUI-MingImage\output\spiky_man_mouth_rig"))
    p.add_argument("--hand-dir", type=Path, default=Path(r"F:\ComfyUI-MingImage\output\spiky_man_side_hand_rig"))
    p.add_argument("--out-dir", type=Path, default=Path(r"F:\ComfyUI-MingImage\output\spiky_man_side_rig\animations"))
    p.add_argument("--cycles", type=int, default=2, help="Number of full walk strides in the loop")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--stride-s", type=float, default=1.08)
    args = p.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load body rig
    sk = json.loads((args.body_dir / "rig_skeleton.json").read_text(encoding="utf-8"))
    W, H = int(sk["canvas"][0]), int(sk["canvas"][1])
    piv = sk["pivots"]
    rest = sk["rest_angles_cw_from_down"]
    ground_y = float(sk["foot_y"])

    layers = {}
    for lp in sorted(args.body_dir.glob("L*.png")):
        layers[lp.stem[4:]] = np.array(Image.open(lp).convert("RGBA"), dtype=np.float32)

    # Symmetrize hip sockets & calibrate shoe rest angles
    hip_cx = 0.5 * (piv["hip_near"][0] + piv["hip_far"][0])
    hip_cy = 0.5 * (piv["hip_near"][1] + piv["hip_far"][1]) + 4.0
    piv["hip_near"] = [hip_cx - 2.0, hip_cy]
    piv["hip_far"] = [hip_cx + 2.0, hip_cy]

    near_sole = shoe_sole_points(layers["Near_Shoe"])
    far_sole = shoe_sole_points(layers["Far_Shoe"])
    def shoe_rest_deg(pts):
        return 0.0 if len(pts) < 2 else math.degrees(math.atan2(pts[-1][1] - pts[0][1], max(1.0, pts[-1][0] - pts[0][0])))
    rest_shoe_n = shoe_rest_deg(near_sole)
    rest_shoe_f = shoe_rest_deg(far_sole)

    leg_len = math.hypot(piv["knee_near"][0] - piv["hip_near"][0], piv["knee_near"][1] - piv["hip_near"][1]) + \
              math.hypot(piv["ank_near"][0] - piv["knee_near"][0], piv["ank_near"][1] - piv["knee_near"][1])
    stride_px = 1.25 * leg_len

    # Load 7 aligned mouth-phoneme viseme heads (collar stripped) and align directly onto body head coordinates!
    viseme_names = ["closed", "open", "wide", "pucker", "bite", "tongue", "closed_blink"]
    viseme_heads = {}
    for vn in viseme_names:
        viseme_heads[vn] = strip_green_collar_from_viseme(Image.open(args.mouth_dir / f"head_{vn}.png"))

    # Compute exact static transform mapping viseme_head (384x384) -> body head rest position (512x512)!
    # Body head bbox is x=[221..292], y=[30..109] (w=71, h=79); viseme head (no collar) is x=[77..306], y=[31..298]
    vh_ref = viseme_heads["closed"]
    vm = vh_ref[..., 3] > 25
    vys, vxs = np.where(vm)
    v_cx, v_top, v_w = 0.5 * (float(vxs.min()) + float(vxs.max())), float(vys.min()), float(vxs.max() - vxs.min())

    # Scale slightly generous (1.06x) so the crisp talking mouth reads clearly at full-body scale!
    head_scale = (75.0 / max(1.0, v_w))
    # Target head center X = 256.5, top of spiky hair Y = 26.0 (so neck base tucks smoothly into Torso collar at y=100..112!)
    M_viseme_to_body = (
        mat_translate(256.5, 25.0)
        @ mat_scale(head_scale, head_scale)
        @ mat_translate(-v_cx, -v_top)
    )

    # Load 12-layer articulated side-profile hand renderer (fast 256x256 work buffer)!
    hand_renderer = ArticulatedHandRenderer(args.hand_dir, work_size=256)
    # Exact anatomical side-profile scale on 256x256 buffer (skin length ~174px -> ~44px, slim side profile ~20px!)
    hand_sx = 0.255 if hand_renderer.is_horiz else 0.155
    hand_sy = 0.185 if hand_renderer.is_horiz else 0.155

    def render_at(phi_global: float, total_cycles: int) -> np.ndarray:
        phi = phi_global % 1.0
        phi_opp = (phi + 0.5) % 1.0
        t_loop = phi_global / max(1, total_cycles)
        w = 2.0 * math.pi * phi

        # Fist clench/open envelope across the 2-stride loop (opens -> clenches tightly -> holds -> opens!)
        t_fist = t_loop
        # Raise Near Arm slightly forward during the fist-clench showcase so the clenching/opening fingers are in clear silhouette!
        clench_env = digit_curl_env(t_fist, 0.06, 0.35, 0.62, 0.90)

        # Legs
        th_n_target = float(THIGH_SPLINE(phi))
        sh_n_target = th_n_target + max(0.0, float(KNEE_FLEX_SPLINE(phi)))
        ank_n_target = float(ANKLE_SPLINE(phi))

        th_f_target = float(THIGH_SPLINE(phi_opp))
        sh_f_target = th_f_target + max(0.0, float(KNEE_FLEX_SPLINE(phi_opp)))
        ank_f_target = float(ANKLE_SPLINE(phi_opp))

        # Arms: Near arm naturally raises slightly forward during clench so the clenched/opening fist stands out against clean white space!
        ua_n_target = float(ARM_SWING_SPLINE(phi)) - 22.0 * clench_env
        el_n_flex = max(4.0, float(ELBOW_FLEX_SPLINE(phi)) + 28.0 * clench_env)
        fa_n_target = ua_n_target - el_n_flex
        wr_n_delta = float(WRIST_LAG_SPLINE(phi)) - 8.0 * clench_env

        ua_f_target = float(ARM_SWING_SPLINE(phi_opp))
        el_f_flex = max(4.0, float(ELBOW_FLEX_SPLINE(phi_opp)))
        fa_f_target = ua_f_target - el_f_flex
        wr_f_delta = float(WRIST_LAG_SPLINE(phi_opp))

        pelvis_rot = 1.5 + 1.6 * math.sin(2.0 * w - 0.5)
        torso_lean = 3.2 + 1.8 * math.sin(2.0 * w - 0.8)
        head_rot = -(pelvis_rot + torso_lean) * 0.72 - 1.2 * math.sin(2.0 * w - 1.2) + 1.8 * math.sin(2.0 * math.pi * t_loop * 3.0)

        def build_matrices(pelvis_ty: float, pelvis_tx: float):
            M_pel = mat_pivot(*piv["pelvis"], deg=pelvis_rot, tx=pelvis_tx, ty=pelvis_ty)

            # Near Leg
            d_th_n = th_n_target - rest["thigh_near"] - pelvis_rot
            M_th_n = M_pel @ mat_pivot(*piv["hip_near"], deg=d_th_n)
            cur_th_n = pelvis_rot + d_th_n + rest["thigh_near"]
            d_sh_n = sh_n_target - (rest["shin_near"] + (cur_th_n - rest["thigh_near"]))
            M_sh_n = M_th_n @ mat_pivot(*piv["knee_near"], deg=d_sh_n)
            cur_sh_n = cur_th_n + d_sh_n
            d_ank_n = ank_n_target - rest_shoe_n - (cur_sh_n - rest["shin_near"])
            M_shoe_n = M_sh_n @ mat_pivot(*piv["ank_near"], deg=d_ank_n)

            # Far Leg
            d_th_f = th_f_target - rest["thigh_far"] - pelvis_rot
            M_th_f = M_pel @ mat_pivot(*piv["hip_far"], deg=d_th_f)
            cur_th_f = pelvis_rot + d_th_f + rest["thigh_far"]
            d_sh_f = sh_f_target - (rest["shin_far"] + (cur_th_f - rest["thigh_far"]))
            M_sh_f = M_th_f @ mat_pivot(*piv["knee_far"], deg=d_sh_f)
            cur_sh_f = cur_th_f + d_sh_f
            d_ank_f = ank_f_target - rest_shoe_f - (cur_sh_f - rest["shin_far"])
            M_shoe_f = M_sh_f @ mat_pivot(*piv["ank_far"], deg=d_ank_f)

            # Torso & Head
            M_tor = M_pel @ mat_pivot(*piv["torso"], deg=torso_lean, ty=-1.2 * math.sin(2.0 * w))
            M_head = M_tor @ mat_pivot(*piv["head"], deg=head_rot, ty=-0.8 * math.sin(2.0 * w - 0.9))

            # Near Arm
            tor_w = pelvis_rot + torso_lean
            d_ua_n = ua_n_target - rest["uarm_near"] - tor_w
            M_ua_n = M_tor @ mat_pivot(*piv["sh_near"], deg=d_ua_n)
            cur_ua_n = tor_w + d_ua_n + rest["uarm_near"]
            d_fa_n = fa_n_target - (rest["farm_near"] + (cur_ua_n - rest["uarm_near"]))
            M_fa_n = M_ua_n @ mat_pivot(*piv["el_near"], deg=d_fa_n)

            # Far Arm
            d_ua_f = ua_f_target - rest["uarm_far"] - tor_w
            M_ua_f = M_tor @ mat_pivot(*piv["sh_far"], deg=d_ua_f)
            cur_ua_f = tor_w + d_ua_f + rest["uarm_far"]
            d_fa_f = fa_f_target - (rest["farm_far"] + (cur_ua_f - rest["uarm_far"]))
            M_fa_f = M_ua_f @ mat_pivot(*piv["el_far"], deg=d_fa_f)

            return {
                "pel": M_pel, "tor": M_tor, "head": M_head,
                "th_n": M_th_n, "sh_n": M_sh_n, "shoe_n": M_shoe_n,
                "th_f": M_th_f, "sh_f": M_sh_f, "shoe_f": M_shoe_f,
                "ua_n": M_ua_n, "fa_n": M_fa_n,
                "ua_f": M_ua_f, "fa_f": M_fa_f,
            }

        # Solve exact ground contact
        M0 = build_matrices(0.0, 0.0)
        max_y = max(
            max(apply_pt(M0["shoe_n"], pt)[1] for pt in near_sole),
            max(apply_pt(M0["shoe_f"], pt)[1] for pt in far_sole),
        )
        pelvis_ty = ground_y - max_y
        pelvis_tx = 2.5 * math.sin(2.0 * w)
        M = build_matrices(pelvis_ty, pelvis_tx)

        xs_all = [apply_pt(M["shoe_n"], pt)[0] for pt in near_sole] + [apply_pt(M["shoe_f"], pt)[0] for pt in far_sole]
        shadow_cx = 0.5 * (min(xs_all) + max(xs_all))
        shadow_rx = max(46.0, 0.55 * (max(xs_all) - min(xs_all)) + 20.0)
        canvas = make_studio_floor_bg(W, H, ground_y, phi_global * stride_px, shadow_cx, shadow_rx)

        # Render live articulated 12-layer hand RGBA for Near & Far wrists!
        hand_rgba_near = hand_renderer.render_rgba(t_fist)
        hand_rgba_far = hand_renderer.render_rgba((t_fist + 0.12) % 1.0)

        # Mount slim side-profile articulated hand onto live forearm wrist
        wx_h, wy_h = hand_renderer.wrist_anchor
        base_rot_offset = 90.0 if hand_renderer.is_horiz else 180.0
        M_hand_near_local = (
            mat_translate(*piv["wr_near"])
            @ mat_rotate_deg(base_rot_offset + rest["farm_near"] + wr_n_delta)
            @ mat_scale(hand_sx, hand_sy)
            @ mat_translate(-wx_h, -wy_h)
        )
        M_hand_near = M["fa_n"] @ M_hand_near_local

        M_hand_far_local = (
            mat_translate(*piv["wr_far"])
            @ mat_rotate_deg(base_rot_offset + rest["farm_far"] + wr_f_delta)
            @ mat_scale(hand_sx * 0.94, hand_sy * 0.94)
            @ mat_translate(-wx_h, -wy_h)
        )
        M_hand_far = M["fa_f"] @ M_hand_far_local

        # Select active mouth phoneme viseme for current frame!
        active_vis = "closed"
        for ct, cv in SPEECH_CUES_NORM:
            if ct <= t_loop:
                active_vis = cv
            else:
                break
        M_head_viseme = M["head"] @ M_viseme_to_body

        # Back-to-front draw order:
        # Far Hand (tucked under Far Forearm cuff!) -> Far Arm -> Far Leg -> Pelvis ->
        # Mounted Viseme Head (neck tucked behind Torso collar!) -> Torso ->
        # Near Leg -> Near Hand (tucked under Near Forearm cuff!) -> Near Arm
        composite_layer(canvas, warp_rgba_affine(hand_rgba_far, M_hand_far, (W, H)))
        for lname, mat in [
            ("Far_Forearm", M["fa_f"]),
            ("Far_UpperArm", M["ua_f"]),
            ("Far_Shoe", M["shoe_f"]),
            ("Far_Shin", M["sh_f"]),
            ("Far_Thigh", M["th_f"]),
            ("Pelvis_Cap", M["pel"]),
        ]:
            composite_layer(canvas, warp_rgba_affine(layers[lname], mat, (W, H)))

        # Mounted phoneme head tucked right behind Torso's turtleneck collar!
        composite_layer(canvas, warp_rgba_affine(viseme_heads[active_vis], M_head_viseme, (W, H)))
        composite_layer(canvas, warp_rgba_affine(layers["Torso"], M["tor"], (W, H)))

        for lname, mat in [
            ("Near_Shoe", M["shoe_n"]),
            ("Near_Shin", M["sh_n"]),
            ("Near_Thigh", M["th_n"]),
        ]:
            composite_layer(canvas, warp_rgba_affine(layers[lname], mat, (W, H)))

        # Mounted articulated 12-layer Near Hand tucked cleanly into Near_Forearm's green sleeve cuff!
        composite_layer(canvas, warp_rgba_affine(hand_rgba_near, M_hand_near, (W, H)))
        composite_layer(canvas, warp_rgba_affine(layers["Near_UpperArm"], M["ua_n"], (W, H)))
        composite_layer(canvas, warp_rgba_affine(layers["Near_Forearm"], M["fa_n"], (W, H)))

        return np.clip(np.round(canvas), 0, 255).astype(np.uint8)

    # 1. Render 8-frame inspection strip showing Walk + Talk + Fist Clench/Release together
    strip_labels = [
        (0.02, "1. Walk + Open Hand (Closed)"),
        (0.18, "2. Curling Fingers (Tongue/Wide)"),
        (0.32, "3. Tightening Fist (Open AH)"),
        (0.47, "4. Clenched Fist (Pucker/Thumb Lock)"),
        (0.56, "5. Fist Hold + Eye Blink"),
        (0.68, "6. Thumb Unhooks (Bite F/V)"),
        (0.80, "7. Fingers Unfurling (Open/Pucker)"),
        (0.93, "8. Wide Open Hand (Tongue/Walk)"),
    ]
    tile, pad, hdr, lh = 236, 8, 36, 22
    sheet = Image.new("RGB", (4 * (tile + pad) + pad, hdr + 2 * (tile + lh + pad) + pad), (22, 24, 30))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 10), "Unified Expressive Walk: Realistic Gait + Mounted 7-Viseme Talking Mouth + 12-Layer Articulated Fist Clench/Open", fill=(245, 245, 245))
    for i, (tl, lbl) in enumerate(strip_labels):
        fr = render_at(tl * args.cycles, args.cycles)
        im_s = Image.fromarray(fr, "RGB").resize((tile, tile), Image.LANCZOS)
        r_i, c_i = divmod(i, 4)
        x = pad + c_i * (tile + pad)
        y = hdr + pad + r_i * (tile + lh + pad)
        sheet.paste(im_s, (x, y))
        draw.text((x + 4, y + tile + 3), lbl, fill=(235, 235, 235))
    sheet_path = out_dir / "man_walk_talk_fist_8frames.png"
    sheet.save(sheet_path)
    print("Saved 8-frame unified sheet:", sheet_path, flush=True)

    # 2. Render seamless looping 30 FPS GIF
    n_gif = max(36, int(round(args.stride_s * args.fps * args.cycles)))
    gif_frames = []
    for fi in range(n_gif):
        phi_g = (fi / n_gif) * args.cycles
        fr = render_at(phi_g, args.cycles)
        gif_frames.append(Image.fromarray(fr, "RGB").resize((384, 384), Image.LANCZOS).quantize(colors=128, method=Image.Quantize.MEDIANCUT))
    gif_path = out_dir / "man_walk_talk_fist.gif"
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=int(round(1000.0 / args.fps)), loop=0, optimize=True)
    print(f"Saved unified walk+talk+fist GIF: {gif_path} ({len(gif_frames)} frames, {gif_path.stat().st_size / 1024:.1f} KB)", flush=True)

    # 3. Render 60 FPS MP4 via PyAV
    try:
        import av
        mp4_fps = 60
        n_mp4 = int(round(args.stride_s * mp4_fps * args.cycles))
        mp4_path = out_dir / "man_walk_talk_fist.mp4"
        with av.open(str(mp4_path), mode="w") as container:
            stream = container.add_stream("libx264", rate=mp4_fps)
            stream.width = W
            stream.height = H
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "18", "preset": "medium"}
            for fi in range(n_mp4):
                phi_g = (fi / n_mp4) * args.cycles
                fr = render_at(phi_g, args.cycles)
                vf = av.VideoFrame.from_ndarray(fr, format="rgb24")
                for pkt in stream.encode(vf):
                    container.mux(pkt)
            for pkt in stream.encode():
                container.mux(pkt)
        print(f"Saved 60 FPS MP4: {mp4_path} ({n_mp4} frames)", flush=True)
    except Exception as exc:
        print(f"Skipping MP4 export ({exc})", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
