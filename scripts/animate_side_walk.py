#!/usr/bin/env python3
"""
Realistic 2D Side-Profile Biomechanical FK Walk Cycle Animator for Ming-Image Cutout Rigs.

Reads an articulated side-profile cutout rig + `rig_skeleton.json` produced by
`rig_side_profile.py` and renders:
  - A seamless looping animated GIF (for GitHub/web preview)
  - A smooth 60 FPS H.264 MP4 (when PyAV is installed)
  - An 8-phase gait contact sheet PNG (Contact -> Down -> Passing -> Push-Off ...)

Uses canonical 8-phase human gait curves (hip flexion/extension, strict >=0 knee
flexion, heel-strike/toe-off ankle roll, exact ground-contact pelvis solver with
zero foot floating, opposite arm pendulum with delayed elbow/wrist follow-through,
torso lean, head stabilization, eye blink, and parallax ground motion matched to
the planted foot velocity).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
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


def apply_point(M: np.ndarray, pt: tuple[float, float]) -> tuple[float, float]:
    v = M @ np.array([pt[0], pt[1], 1.0], dtype=np.float64)
    return float(v[0]), float(v[1])


def warp_rgba_affine(arr: np.ndarray, M_forward: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    W, H = size
    M_inv = np.linalg.inv(M_forward)
    coeffs = (M_inv[0, 0], M_inv[0, 1], M_inv[0, 2], M_inv[1, 0], M_inv[1, 1], M_inv[1, 2])
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")
    warped = im.transform((W, H), Image.AFFINE, coeffs, resample=Image.BICUBIC)
    return np.array(warped, dtype=np.float32)


def composite_layer(canvas_rgb: np.ndarray, layer_rgba: np.ndarray) -> None:
    a = np.clip(layer_rgba[..., 3:4] / 255.0, 0.0, 1.0)
    canvas_rgb[:] = layer_rgba[..., :3] * a + canvas_rgb * (1.0 - a)


def make_periodic_spline(vals_8: list[float]) -> CubicSpline:
    """Create a C2-continuous periodic spline over phi in [0, 1] from 8 evenly spaced gait phases."""
    t = np.linspace(0.0, 1.0, 9)
    y = np.array(vals_8 + [vals_8[0]], dtype=np.float64)
    return CubicSpline(t, y, bc_type="periodic")


# Canonical human walk cycle curves (screen CW degrees from straight-down: - = forward right, + = backward left)
# Phases: 0=Contact, 1=Down, 2=Passing, 3=PushOff, 4=ToeOff, 5=InitSwing, 6=MidSwing, 7=TermSwing
THIGH_SPLINE = make_periodic_spline([-22.0, -14.0,  0.0, +15.0, +21.0,  +6.0, -13.0, -25.0])
KNEE_FLEX_SPLINE = make_periodic_spline([ 4.0,  15.0,  5.0,  10.0,  34.0,  50.0,  42.0,  12.0])  # >= 0 (bends backward)
ANKLE_SPLINE = make_periodic_spline([-11.0,   1.0,  0.0,  11.0,  20.0,   9.0,  -3.0, -10.0])     # - = toe up, + = toe down

# Opposite arm swing (when Near leg is at Contact phi=0 forward, Near arm is back!)
ARM_SWING_SPLINE = make_periodic_spline([+18.0, +19.0,  +5.0, -11.0, -21.0, -19.0,  -4.0, +11.0])
ELBOW_FLEX_SPLINE = make_periodic_spline([11.0,  10.0,  14.0,  24.0,  32.0,  28.0,  18.0,  13.0])  # >= 0 (bends forward)
WRIST_LAG_SPLINE = make_periodic_spline([ +5.0,  +7.0,  +3.0,  -4.0,  -7.0,  -5.0,  -1.0,  +3.0])


def shoe_sole_points(shoe_arr: np.ndarray) -> list[tuple[float, float]]:
    """Extract heel, arch, and toe sole sample points on a shoe RGBA layer for exact ground contact."""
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


def blink_amount(t_norm: float, center: float = 0.72, half_w: float = 0.035) -> float:
    d = abs(t_norm - center)
    if d >= half_w:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * d / half_w))


def make_studio_floor_bg(W: int, H: int, ground_y: float, scroll_x: float, shadow_cx: float, shadow_rx: float) -> np.ndarray:
    """Clean light studio background with a crisp ground line, parallax floor ticks, and soft contact shadow."""
    yy, xx = np.indices((H, W), dtype=np.float32)
    r = np.hypot((xx - W * 0.5) / (W * 0.72), (yy - H * 0.42) / (H * 0.72))
    bg = np.clip(252.0 - 14.0 * (r ** 2), 232.0, 252.0)
    canvas = np.stack([bg, bg, np.clip(bg + 3.0, 0, 255)], axis=-1)

    # Subtle floor plane below ground_y
    floor_mask = yy >= ground_y
    canvas[floor_mask, 0] -= 9.0
    canvas[floor_mask, 1] -= 8.0
    canvas[floor_mask, 2] -= 5.0

    # Crisp horizon/ground rule line
    line_mask = (yy >= ground_y - 0.8) & (yy <= ground_y + 1.2)
    canvas[line_mask] = np.array([185.0, 190.0, 200.0], dtype=np.float32)

    # Parallax floor distance markers scrolling cleanly at foot speed (eliminates treadmill ambiguity!)
    spacing = 72.0
    for k in range(-2, int(W / spacing) + 3):
        tx = (k * spacing - (scroll_x % spacing))
        if 8 <= tx <= W - 8:
            tick = (yy >= ground_y + 2.0) & (yy <= ground_y + 10.0) & (np.abs(xx - tx) <= 1.2)
            canvas[tick] = np.array([196.0, 201.0, 210.0], dtype=np.float32)

    # Soft ground contact shadow directly under the feet
    sh = np.exp(-(((xx - shadow_cx) / max(32.0, shadow_rx)) ** 2 + ((yy - (ground_y + 2.0)) / 7.5) ** 2) * 2.2)
    canvas -= sh[..., None] * 34.0
    return np.clip(canvas, 0.0, 255.0)


def load_side_layers(rig_dir: Path) -> dict[str, np.ndarray]:
    out = {}
    for p in sorted(rig_dir.glob("L*.png")):
        name = p.stem[4:]  # strip L##_
        out[name] = np.array(Image.open(p).convert("RGBA"), dtype=np.float32)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Render realistic side-profile walk cycle from Ming-Image cutout rig.")
    p.add_argument("rig_dir", type=Path)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--cycles", type=int, default=2, help="Number of full walk strides in the loop")
    p.add_argument("--fps", type=int, default=30, help="GIF FPS (default 30)")
    p.add_argument("--stride-s", type=float, default=0.96, help="Seconds per full 2-step stride (default 0.96s)")
    args = p.parse_args()

    rig_dir = args.rig_dir.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir else (rig_dir / "animations")
    out_dir.mkdir(parents=True, exist_ok=True)

    sk = json.loads((rig_dir / "rig_skeleton.json").read_text(encoding="utf-8"))
    W, H = int(sk["canvas"][0]), int(sk["canvas"][1])
    piv = sk["pivots"]
    rest = sk["rest_angles_cw_from_down"]
    ground_y = float(sk["foot_y"])

    layers = load_side_layers(rig_dir)
    near_sole = shoe_sole_points(layers["Near_Shoe"])
    far_sole = shoe_sole_points(layers["Far_Shoe"])

    # Symmetrize hip & shoulder sockets inside the torso/pelvis core (strict 90-deg side profile!)
    hip_cx = 0.5 * (piv["hip_near"][0] + piv["hip_far"][0])
    hip_cy = 0.5 * (piv["hip_near"][1] + piv["hip_far"][1]) + 4.0
    piv["hip_near"] = [hip_cx - 2.0, hip_cy]
    piv["hip_far"] = [hip_cx + 2.0, hip_cy]

    # Measure each shoe's rest sole angle (CW deg from horizontal) so both feet strike symmetrically!
    def shoe_rest_deg(sole_pts: list[tuple[float, float]]) -> float:
        if len(sole_pts) < 2:
            return 0.0
        p0, p1 = sole_pts[0], sole_pts[-1]
        return math.degrees(math.atan2(p1[1] - p0[1], max(1.0, p1[0] - p0[0])))

    rest_shoe_n = shoe_rest_deg(near_sole)
    rest_shoe_f = shoe_rest_deg(far_sole)
    print(f"Measured shoe rest angles (CW from flat): near={rest_shoe_n:.1f} deg, far={rest_shoe_f:.1f} deg", flush=True)

    # Compute exact leg length for realistic ground scroll distance per stride (~1.25 * leg_len)
    leg_len = math.hypot(piv["knee_near"][0] - piv["hip_near"][0], piv["knee_near"][1] - piv["hip_near"][1]) + \
              math.hypot(piv["ank_near"][0] - piv["knee_near"][0], piv["ank_near"][1] - piv["knee_near"][1])
    stride_px = 1.25 * leg_len

    # Eye centroid for subtle blink
    eye_mask = layers["Eye_Brow"][..., 3] > 20 if "Eye_Brow" in layers else np.zeros((H, W), dtype=bool)
    if eye_mask.any():
        eys, exs = np.where(eye_mask)
        eye_p = (float(exs.mean()), float(eys.mean()) + 1.5)
    else:
        eye_p = (piv["head"][0] + 18.0, piv["head"][1] - 24.0)

    def render_at(phi_global: float, total_cycles: int) -> tuple[np.ndarray, float]:
        phi = phi_global % 1.0
        phi_opp = (phi + 0.5) % 1.0
        w = 2.0 * math.pi * phi

        # Target world-space angles (CW from straight down)
        th_n_target = float(THIGH_SPLINE(phi))
        kn_n_flex = max(0.0, float(KNEE_FLEX_SPLINE(phi)))
        sh_n_target = th_n_target + kn_n_flex
        ank_n_target = float(ANKLE_SPLINE(phi))

        th_f_target = float(THIGH_SPLINE(phi_opp))
        kn_f_flex = max(0.0, float(KNEE_FLEX_SPLINE(phi_opp)))
        sh_f_target = th_f_target + kn_f_flex
        ank_f_target = float(ANKLE_SPLINE(phi_opp))

        # Arm world-space targets (opposite leg!)
        ua_n_target = float(ARM_SWING_SPLINE(phi))
        el_n_flex = max(4.0, float(ELBOW_FLEX_SPLINE(phi)))
        fa_n_target = ua_n_target - el_n_flex  # negative = forward bend!
        wr_n_delta = float(WRIST_LAG_SPLINE(phi))

        ua_f_target = float(ARM_SWING_SPLINE(phi_opp))
        el_f_flex = max(4.0, float(ELBOW_FLEX_SPLINE(phi_opp)))
        fa_f_target = ua_f_target - el_f_flex
        wr_f_delta = float(WRIST_LAG_SPLINE(phi_opp))

        # Convert world targets to local relative joint deltas from measured rest angles!
        # Pelvis subtle pitch + forward walk lean (+3.5 deg CW leans left? Wait: facing RIGHT -> forward lean is +CW?
        # Check: in screen coords (+x right, +y down), rotating torso around bottom pivot by +deg moves top (dy < 0)
        # by x' = -dy * sin(deg) > 0 => leans RIGHT (forward)! So +deg = lean FORWARD!
        pelvis_rot = 1.5 + 1.6 * math.sin(2.0 * w - 0.5)
        torso_lean = 3.2 + 1.8 * math.sin(2.0 * w - 0.8)
        head_rot = -(pelvis_rot + torso_lean) * 0.72 - 1.2 * math.sin(2.0 * w - 1.2)
        hair_rot = 2.0 * math.sin(2.0 * w - 1.6)

        # First compute provisional FK with pelvis_ty = 0 to solve exact ground contact!
        def build_matrices(pelvis_ty: float, pelvis_tx: float):
            M_pel = mat_pivot(*piv["pelvis"], deg=pelvis_rot, tx=pelvis_tx, ty=pelvis_ty)

            # Near Leg (Hip -> Knee -> Ankle)
            d_th_n = th_n_target - rest["thigh_near"] - pelvis_rot
            M_th_n = M_pel @ mat_pivot(*piv["hip_near"], deg=d_th_n)
            cur_th_n_world = pelvis_rot + d_th_n + rest["thigh_near"]
            d_sh_n = sh_n_target - (rest["shin_near"] + (cur_th_n_world - rest["thigh_near"]))
            M_sh_n = M_th_n @ mat_pivot(*piv["knee_near"], deg=d_sh_n)
            cur_sh_n_world = cur_th_n_world + d_sh_n
            # Shoe level compensation using measured rest sole angle so both feet heel-strike symmetrically
            d_ank_n = ank_n_target - rest_shoe_n - (cur_sh_n_world - rest["shin_near"])
            M_shoe_n = M_sh_n @ mat_pivot(*piv["ank_near"], deg=d_ank_n)

            # Far Leg (Hip -> Knee -> Ankle)
            d_th_f = th_f_target - rest["thigh_far"] - pelvis_rot
            M_th_f = M_pel @ mat_pivot(*piv["hip_far"], deg=d_th_f)
            cur_th_f_world = pelvis_rot + d_th_f + rest["thigh_far"]
            d_sh_f = sh_f_target - (rest["shin_far"] + (cur_th_f_world - rest["thigh_far"]))
            M_sh_f = M_th_f @ mat_pivot(*piv["knee_far"], deg=d_sh_f)
            cur_sh_f_world = cur_th_f_world + d_sh_f
            d_ank_f = ank_f_target - rest_shoe_f - (cur_sh_f_world - rest["shin_far"])
            M_shoe_f = M_sh_f @ mat_pivot(*piv["ank_far"], deg=d_ank_f)

            # Torso -> Head -> Hair -> Arms
            M_tor = M_pel @ mat_pivot(*piv["torso"], deg=torso_lean, ty=-1.2 * math.sin(2.0 * w))
            M_head = M_tor @ mat_pivot(*piv["head"], deg=head_rot, ty=-0.8 * math.sin(2.0 * w - 0.9))
            M_hair = M_head @ mat_pivot(*piv["hair"], deg=hair_rot)

            tor_world = pelvis_rot + torso_lean
            # Near Arm
            d_ua_n = ua_n_target - rest["uarm_near"] - tor_world
            M_ua_n = M_tor @ mat_pivot(*piv["sh_near"], deg=d_ua_n)
            cur_ua_n_world = tor_world + d_ua_n + rest["uarm_near"]
            d_fa_n = fa_n_target - (rest["farm_near"] + (cur_ua_n_world - rest["uarm_near"]))
            M_fa_n = M_ua_n @ mat_pivot(*piv["el_near"], deg=d_fa_n)
            M_ha_n = M_fa_n @ mat_pivot(*piv["wr_near"], deg=wr_n_delta)

            # Far Arm
            d_ua_f = ua_f_target - rest["uarm_far"] - tor_world
            M_ua_f = M_tor @ mat_pivot(*piv["sh_far"], deg=d_ua_f)
            cur_ua_f_world = tor_world + d_ua_f + rest["uarm_far"]
            d_fa_f = fa_f_target - (rest["farm_far"] + (cur_ua_f_world - rest["uarm_far"]))
            M_fa_f = M_ua_f @ mat_pivot(*piv["el_far"], deg=d_fa_f)
            M_ha_f = M_fa_f @ mat_pivot(*piv["wr_far"], deg=wr_f_delta)

            return {
                "pel": M_pel, "tor": M_tor, "head": M_head, "hair": M_hair,
                "th_n": M_th_n, "sh_n": M_sh_n, "shoe_n": M_shoe_n,
                "th_f": M_th_f, "sh_f": M_sh_f, "shoe_f": M_shoe_f,
                "ua_n": M_ua_n, "fa_n": M_fa_n, "ha_n": M_ha_n,
                "ua_f": M_ua_f, "fa_f": M_fa_f, "ha_f": M_ha_f,
            }

        # Solve exact ground contact: lowest sole point sits cleanly on `ground_y`!
        M0 = build_matrices(0.0, 0.0)
        sole_pts_n = [apply_point(M0["shoe_n"], pt) for pt in near_sole]
        sole_pts_f = [apply_point(M0["shoe_f"], pt) for pt in far_sole]
        max_y = max(max(p[1] for p in sole_pts_n), max(p[1] for p in sole_pts_f))
        pelvis_ty = ground_y - max_y
        pelvis_tx = 2.5 * math.sin(2.0 * w)

        M = build_matrices(pelvis_ty, pelvis_tx)
        xs_all = [apply_point(M["shoe_n"], pt)[0] for pt in near_sole] + [apply_point(M["shoe_f"], pt)[0] for pt in far_sole]
        shadow_cx = 0.5 * (min(xs_all) + max(xs_all))
        shadow_rx = max(46.0, 0.55 * (max(xs_all) - min(xs_all)) + 20.0)

        scroll_x = phi_global * stride_px
        canvas = make_studio_floor_bg(W, H, ground_y, scroll_x, shadow_cx, shadow_rx)

        # Eye blink once across the multi-cycle loop
        t_loop = phi_global / max(1, total_cycles)
        bl = blink_amount(t_loop, center=0.68, half_w=0.032)
        eye_M = M["head"] @ mat_pivot(*eye_p, sy=max(0.10, 1.0 - 0.90 * bl))

        # Strict back-to-front anatomical draw order for right-facing side profile:
        # Far Arm -> Far Leg (Shoe < Shin < Thigh) -> Pelvis/Torso -> Head/Eye/Hair -> Near Leg (Shoe < Shin < Thigh) -> Near Arm
        draw_order = [
            ("Far_Hand", M["ha_f"]),
            ("Far_Forearm", M["fa_f"]),
            ("Far_UpperArm", M["ua_f"]),
            ("Far_Shoe", M["shoe_f"]),
            ("Far_Shin", M["sh_f"]),
            ("Far_Thigh", M["th_f"]),
            ("Pelvis_Cap", M["pel"]),
            ("Torso", M["tor"]),
            ("Head_Base", M["head"]),
            ("Eye_Brow", eye_M),
            ("Hair", M["hair"]),
            ("Near_Shoe", M["shoe_n"]),
            ("Near_Shin", M["sh_n"]),
            ("Near_Thigh", M["th_n"]),
            ("Near_UpperArm", M["ua_n"]),
            ("Near_Forearm", M["fa_n"]),
            ("Near_Hand", M["ha_n"]),
        ]
        for lname, mat in draw_order:
            if lname in layers:
                warped = warp_rgba_affine(layers[lname], mat, (W, H))
                composite_layer(canvas, warped)

        return np.clip(np.round(canvas), 0, 255).astype(np.uint8), pelvis_ty

    # 1. Render 8-Phase Gait Contact Sheet (one crisp row of 8 phases!)
    phase_names = [
        "1. Contact", "2. Down", "3. Passing", "4. Push-Off",
        "5. Contact (L)", "6. Down (L)", "7. Passing (L)", "8. Push-Off (L)",
    ]
    tile, pad, hdr, lh = 224, 8, 36, 22
    sheet = Image.new("RGB", (4 * (tile + pad) + pad, hdr + 2 * (tile + lh + pad) + pad), (22, 24, 30))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 10), "Realistic 8-Phase Side-Profile Walk Cycle (Ming-Image 18-Layer Rig -> 2D FK Biomechanical Animator)", fill=(245, 245, 245))
    for i, pname in enumerate(phase_names):
        frame, pty = render_at(i / 8.0, 1)
        im_s = Image.fromarray(frame, "RGB").resize((tile, tile), Image.LANCZOS)
        r_i, c_i = divmod(i, 4)
        x = pad + c_i * (tile + pad)
        y = hdr + pad + r_i * (tile + lh + pad)
        sheet.paste(im_s, (x, y))
        draw.text((x + 4, y + tile + 3), f"{pname} (hip dy={pty:+.1f}px)", fill=(235, 235, 235))
    sheet_path = out_dir / "walk_cycle_8phases.png"
    sheet.save(sheet_path)
    print("Saved 8-phase gait sheet:", sheet_path, flush=True)

    # 2. Render seamless looping GIF (30 FPS, 2 full strides = 58 frames)
    n_frames_gif = max(24, int(round(args.stride_s * args.fps * args.cycles)))
    gif_frames = []
    for f_i in range(n_frames_gif):
        phi_g = (f_i / n_frames_gif) * args.cycles
        frame, _ = render_at(phi_g, args.cycles)
        gif_frames.append(Image.fromarray(frame, "RGB").resize((420, 420), Image.LANCZOS))
    gif_path = out_dir / "spiky_man_walk_cycle.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=int(round(1000.0 / args.fps)),
        loop=0,
        optimize=True,
    )
    print(f"Saved looping GIF: {gif_path} ({len(gif_frames)} frames, {gif_path.stat().st_size / 1024:.1f} KB)", flush=True)

    # 3. Render 60 FPS MP4 via PyAV if available
    try:
        import av
        mp4_fps = 60
        n_mp4 = int(round(args.stride_s * mp4_fps * args.cycles))
        mp4_path = out_dir / "spiky_man_walk_cycle.mp4"
        with av.open(str(mp4_path), mode="w") as container:
            stream = container.add_stream("libx264", rate=mp4_fps)
            stream.width = W
            stream.height = H
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "18", "preset": "medium"}
            for f_i in range(n_mp4):
                phi_g = (f_i / n_mp4) * args.cycles
                frame, _ = render_at(phi_g, args.cycles)
                vf = av.VideoFrame.from_ndarray(frame, format="rgb24")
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
