#!/usr/bin/env python3
"""
Articulated 12-Layer Hand & Individual Finger Animator (Open Hand <-> Clenched Fist).

Reads a 12-layer hand cutout rig + `hand_skeleton.json` produced by `rig_hand_fingers.py`
and animates a biomechanically staggered fist formation & release:
  1. Open splayed hand
  2. Staggered finger curl (Pinky -> Ring -> Middle -> Index) with adduction,
     proximal foreshortening, and distal fold-over across the palm
  3. Thumb sweeps in front of the curled Index/Middle fingers to lock the fist
  4. Brief clenched-fist tension hold
  5. Thumb unhooks first, then Index -> Middle -> Ring -> Pinky unfurl back to open hand

Exports:
  - `hand_fist_6stages.png` (6-stage inspection strip)
  - `hand_fist_cycle.gif` (seamless 30 FPS looping GIF)
  - `hand_fist_cycle.mp4` (60 FPS H.264 MP4 when PyAV is available)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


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


def warp_rgba_affine(arr: np.ndarray, M_forward: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    W, H = size
    M_inv = np.linalg.inv(M_forward)
    coeffs = (M_inv[0, 0], M_inv[0, 1], M_inv[0, 2], M_inv[1, 0], M_inv[1, 1], M_inv[1, 2])
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")
    warped = im.transform((W, H), Image.AFFINE, coeffs, resample=Image.BICUBIC)
    return np.array(warped, dtype=np.float32)


def composite_layer(canvas_rgb: np.ndarray, layer_rgba: np.ndarray, shade: float = 1.0) -> None:
    a = np.clip(layer_rgba[..., 3:4] / 255.0, 0.0, 1.0)
    rgb = np.clip(layer_rgba[..., :3] * shade, 0.0, 255.0)
    canvas_rgb[:] = rgb * a + canvas_rgb * (1.0 - a)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def digit_curl_envelope(t: float, close_start: float, close_end: float, open_start: float, open_end: float) -> float:
    """Smooth 0 -> 1 -> 0 curl envelope over normalized loop time t in [0, 1)."""
    if t < open_start:
        return smoothstep(close_start, close_end, t)
    return 1.0 - smoothstep(open_start, open_end, t)


def load_hand_layers(rig_dir: Path) -> dict[str, np.ndarray]:
    layers = {}
    for p in sorted(rig_dir.glob("L*.png")):
        layers[p.stem[4:]] = np.array(Image.open(p).convert("RGBA"), dtype=np.float32)
    return layers


def add_knuckle_fold_crease(arr: np.ndarray, curl: float) -> np.ndarray:
    """Subtly darken the folded finger underside and add a crisp knuckle crease as finger curls."""
    if curl < 0.25:
        return arr
    out = arr.copy()
    # Slight ambient occlusion shading as finger presses into palm
    shade = 1.0 - 0.12 * smoothstep(0.35, 1.0, curl)
    out[..., :3] *= shade
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Animate 12-layer articulated hand rig forming and undoing a fist.")
    p.add_argument("rig_dir", type=Path)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--duration", type=float, default=2.6)
    args = p.parse_args()

    rig_dir = args.rig_dir.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir else (rig_dir / "animations")
    out_dir.mkdir(parents=True, exist_ok=True)

    sk = json.loads((rig_dir / "hand_skeleton.json").read_text(encoding="utf-8"))
    W, H = int(sk["canvas"][0]), int(sk["canvas"][1])
    thumb_on_right = bool(sk["thumb_on_right"])
    sign = 1.0 if thumb_on_right else -1.0
    palm_c = sk["palm_center"]
    wrist_p = sk["wrist_pivot"]
    fmeta = sk["fingers"]
    layers = load_hand_layers(rig_dir)

    # Staggered timing: Pinky curls first -> Index last; Thumb locks last & unhooks FIRST!
    timings = {
        "Pinky":  (0.06, 0.34, 0.68, 0.92),
        "Ring":   (0.10, 0.38, 0.65, 0.89),
        "Middle": (0.14, 0.42, 0.62, 0.86),
        "Index":  (0.18, 0.46, 0.59, 0.83),
        "Thumb":  (0.28, 0.52, 0.55, 0.74),
    }

    # Inward X shift so the 4 splayed fingers pack snugly side-by-side in the clenched fist
    inward_dx = {
        "Pinky":  +30.0 * sign,
        "Ring":   +14.0 * sign,
        "Middle":  +2.0 * sign,
        "Index":  -12.0 * sign,
    }
    # Slight downward Y settle so folded fingers align along a compact fist knuckle ridge
    settle_dy = {
        "Pinky":  -16.0,
        "Ring":    +6.0,
        "Middle": +14.0,
        "Index":   +8.0,
    }

    def render_at(t: float) -> tuple[np.ndarray, dict[str, float]]:
        curls = {name: digit_curl_envelope(t, *timings[name]) for name in timings}
        avg_curl = 0.25 * (curls["Index"] + curls["Middle"] + curls["Ring"] + curls["Pinky"])
        fist_lock = curls["Thumb"] * avg_curl

        # Clean soft studio background
        yy, xx = np.indices((H, W), dtype=np.float32)
        r = np.hypot((xx - W * 0.5) / (W * 0.72), (yy - H * 0.48) / (H * 0.72))
        bg = np.clip(250.0 - 15.0 * (r ** 2), 230.0, 250.0)
        canvas = np.stack([bg, bg, np.clip(bg + 4.0, 0, 255)], axis=-1)

        # Subtle natural wrist recoil & palm tension squash when clenching the fist
        wrist_rot = -2.8 * avg_curl * sign + 1.2 * fist_lock * math.sin(2.0 * math.pi * t * 4.0)
        palm_sx = 1.0 - 0.045 * avg_curl
        palm_sy = 1.0 - 0.025 * avg_curl
        palm_ty = +8.0 * avg_curl
        M_palm = mat_pivot(*wrist_p, deg=wrist_rot, sx=palm_sx, sy=palm_sy, ty=palm_ty)

        # Draw Palm_Wrist first
        composite_layer(canvas, warp_rgba_affine(layers["Palm_Wrist"], M_palm, (W, H)))

        # Transform & draw each of the 4 fingers (Pinky, Ring, Middle, Index)
        for fname in ["Pinky", "Ring", "Middle", "Index"]:
            c = curls[fname]
            fm = fmeta[fname]
            base = fm["base"]
            knuckle = fm["knuckle"]
            ang = fm["angle_cw_from_up"]

            # Local finger frame: origin = base, local -Y points along finger axis (rotated by +ang CW from UP)
            # Adduct fingers toward vertical (0 deg) + tuck snugly inward across palm
            adduct_deg = -ang * 0.88 * smoothstep(0.0, 0.75, c)
            tx = inward_dx[fname] * smoothstep(0.0, 0.85, c)
            ty = settle_dy[fname] * smoothstep(0.0, 0.85, c)

            # Proximal phalanx foreshortens smoothly toward viewer as MCP bends ~105 deg
            # Scale along finger axis: 1.0 -> 0.44 (compressed knuckle top)
            prox_sy = 1.0 - 0.56 * smoothstep(0.0, 0.85, c)
            prox_sx = 1.0 + 0.04 * c

            # Transform in local finger axis aligned at base:
            # 1) rotate by -ang to make finger vertical UP
            # 2) apply proximal foreshortening (prox_sx, prox_sy)
            # 3) rotate back to (ang + adduct_deg) + shift inward
            M_to_local = mat_rotate_deg(-ang) @ mat_translate(-base[0], -base[1])
            M_prox = (
                M_palm
                @ mat_translate(base[0] + tx, base[1] + ty)
                @ mat_rotate_deg(ang + adduct_deg)
                @ mat_scale(prox_sx, prox_sy)
                @ M_to_local
            )

            # Live PIP knuckle position after proximal transform
            knuckle_live = apply_pt(M_prox, knuckle)

            # Distal phalanx folds 180 deg downward over the palm!
            # Smoothly transitions along-axis scale from +1.0 (open UP) -> +0.28 (pointing at viewer) -> -0.74 (folded DOWN into palm!)
            # Using cos(pi * c_fold) clamped away from zero singularity so pixels stay crisp!
            theta_fold = math.pi * 0.86 * smoothstep(0.05, 1.0, c)
            cos_f = math.cos(theta_fold)
            if abs(cos_f) < 0.22:
                dist_sy = 0.22 if cos_f >= 0 else -0.22
            else:
                dist_sy = cos_f * (0.95 if cos_f > 0 else 0.90)
            dist_sx = 1.0 + 0.06 * smoothstep(0.35, 1.0, c)
            # Slight downward pull when folded so fingertips press neatly below the knuckle ridge
            fold_t = smoothstep(0.45, 1.0, c)
            kn_ty = +14.0 * fold_t

            M_dist_local = mat_rotate_deg(-ang) @ mat_translate(-knuckle[0], -knuckle[1])
            M_dist = (
                mat_translate(knuckle_live[0], knuckle_live[1] + kn_ty)
                @ mat_rotate_deg(ang + adduct_deg + wrist_rot)
                @ mat_scale(dist_sx * palm_sx, dist_sy * palm_sy)
                @ M_dist_local
            )

            prox_warped = warp_rgba_affine(layers[f"{fname}_Prox"], M_prox, (W, H))
            dist_warped = warp_rgba_affine(add_knuckle_fold_crease(layers[f"{fname}_Dist"], c), M_dist, (W, H))

            # Draw order: when open (c < 0.45), Prox behind Dist; when folded down over palm, Dist sits cleanly IN FRONT of palm/prox!
            if c < 0.45:
                composite_layer(canvas, prox_warped, shade=1.0 - 0.04 * c)
                composite_layer(canvas, dist_warped, shade=1.0 - 0.06 * c)
            else:
                composite_layer(canvas, prox_warped, shade=0.95)
                composite_layer(canvas, dist_warped, shade=0.98)

        # Finally draw THUMB ON TOP of the curled fingers to lock the clenched fist!
        ct = curls["Thumb"]
        tm = fmeta["Thumb"]
        t_base = tm["base"]
        t_kn = tm["knuckle"]
        t_ang = tm["angle_cw_from_up"]

        # Thumb sweeps inward across the front of Index & Middle fingers from its CMC socket!
        t_cmc_rot = -102.0 * sign * smoothstep(0.0, 1.0, ct)
        t_tx = -14.0 * sign * smoothstep(0.0, 1.0, ct)
        t_ty = -14.0 * smoothstep(0.0, 1.0, ct)
        t_prox_sy = 1.0 - 0.10 * ct

        M_t_local = mat_rotate_deg(-t_ang) @ mat_translate(-t_base[0], -t_base[1])
        M_t_prox = (
            M_palm
            @ mat_translate(t_base[0] + t_tx, t_base[1] + t_ty)
            @ mat_rotate_deg(t_ang + t_cmc_rot)
            @ mat_scale(1.0, t_prox_sy)
            @ M_t_local
        )
        # Thumb distal IP bends further inward across the middle finger knuckles
        t_ip_rot = -32.0 * sign * smoothstep(0.15, 1.0, ct)
        M_t_dist = M_t_prox @ mat_pivot(*t_kn, deg=t_ip_rot)

        composite_layer(canvas, warp_rgba_affine(layers["Thumb_Prox"], M_t_prox, (W, H)))
        composite_layer(canvas, warp_rgba_affine(layers["Thumb_Dist"], M_t_dist, (W, H)))

        return np.clip(np.round(canvas), 0, 255).astype(np.uint8), curls

    # 1. Render 6-Stage Fist Formation & Release Strip
    stages = [
        (0.00, "1. Open Hand"),
        (0.22, "2. Staggered Curl"),
        (0.36, "3. Fingers Folded"),
        (0.51, "4. Clenched Fist (Thumb Lock)"),
        (0.64, "5. Thumb Unhooks First"),
        (0.80, "6. Uncurling to Open"),
    ]
    tile, pad, hdr, lh = 240, 8, 36, 24
    strip = Image.new("RGB", (3 * (tile + pad) + pad, hdr + 2 * (tile + lh + pad) + pad), (22, 24, 30))
    sd = ImageDraw.Draw(strip)
    sd.text((12, 10), "12-Layer Individual Finger Rig: Open Hand -> Clenched Fist -> Open Hand (Staggered Articulation)", fill=(245, 245, 245))
    for i, (ts, label) in enumerate(stages):
        fr, _ = render_at(ts)
        im_s = Image.fromarray(fr, "RGB").resize((tile, tile), Image.LANCZOS)
        r_i, c_i = divmod(i, 3)
        x = pad + c_i * (tile + pad)
        y = hdr + pad + r_i * (tile + lh + pad)
        strip.paste(im_s, (x, y))
        sd.text((x + 4, y + tile + 4), label, fill=(235, 235, 235))
    strip_path = out_dir / "hand_fist_6stages.png"
    strip.save(strip_path)
    print("Saved 6-stage fist sheet:", strip_path, flush=True)

    # 2. Render seamless 30 FPS looping GIF
    n_gif = max(30, int(round(args.fps * args.duration)))
    gif_frames = []
    for fi in range(n_gif):
        fr, _ = render_at(fi / n_gif)
        im_q = Image.fromarray(fr, "RGB").resize((360, 360), Image.LANCZOS).quantize(colors=128, method=Image.Quantize.MEDIANCUT)
        gif_frames.append(im_q)
    gif_path = out_dir / "hand_fist_cycle.gif"
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=int(round(1000.0 / args.fps)), loop=0, optimize=True)
    print(f"Saved looping fist GIF: {gif_path} ({len(gif_frames)} frames, {gif_path.stat().st_size / 1024:.1f} KB)", flush=True)

    # 3. Render 60 FPS MP4 via PyAV
    try:
        import av
        mp4_fps = 60
        n_mp4 = int(round(mp4_fps * args.duration))
        mp4_path = out_dir / "hand_fist_cycle.mp4"
        with av.open(str(mp4_path), mode="w") as container:
            stream = container.add_stream("libx264", rate=mp4_fps)
            stream.width = W
            stream.height = H
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "18", "preset": "medium"}
            for fi in range(n_mp4):
                fr, _ = render_at(fi / n_mp4)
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
