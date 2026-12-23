#!/usr/bin/env python3
"""
Upgraded Side-by-Side Comparison (v2 — Alive, Weighted Upper Body + Zero Rotation Shimmer!):
  LEFT  : A) Kimodo 3D Mocap -> Ground-Locked 2-Bone Leg IK + Real 3D Hip/Chest/Shoulder/Head Upper-Body Drive
  RIGHT : B) 8-Frame Classic Pixel Walk (Williams Contact/Down/Passing/Up + Contrapposto Arm/Helmet/Thompson Follow-Through)

Key craft upgrade:
  - Upper body is NO LONGER frozen: Chest/Torso bobs with real weight, Helmet/Head lags 1 frame behind,
    Near Shoulder/Elbow counter-swings in contrapposto with the stride, and the M1A1 Thompson SMG
    carries natural 1-2 px tactical weight & forward/back rhythm — all using crisp integer pixel offsets
    (+ clean arm elbow articulation) so the rifle barrel and helmet stay razor-sharp with ZERO shimmer!
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, r"F:\PixelRigLab\PixelMotionStudio")
from kinematics_2d import mat_pivot, mat_translate, solve_leg_ik_exact, transform_pt

LAB = Path(r"F:\PixelRigLab\PixelFirst_WW2Soldier_Side")
PARTS_DIR = LAB / "parts"
OUT_GIFS = LAB / "gifs"
OUT_SHEETS = LAB / "sheets"
OUT_GIFS.mkdir(parents=True, exist_ok=True)
OUT_SHEETS.mkdir(parents=True, exist_ok=True)

manifest = json.loads((LAB / "rig_manifest.json").read_text())
PIV = {k: [float(v[0]), float(v[1])] for k, v in manifest["pivots"].items()}

CAN_W, CAN_H = 88, 134
OFF_X, OFF_Y = 16.0, 10.0
ANKLE_FLOOR_Y = OFF_Y + 100.5
BOOT_SOLE_Y = OFF_Y + 115.0
PELVIS_CENTER_X = OFF_X + 22.0


def scale3x(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    pad = np.zeros((h + 2, w + 2, 4), dtype=np.uint8)
    pad[1:-1, 1:-1] = arr
    out = np.repeat(np.repeat(arr, 3, axis=0), 3, axis=1)
    A = pad[0:-2, 0:-2]; B = pad[0:-2, 1:-1]; C = pad[0:-2, 2:]
    D = pad[1:-1, 0:-2]; E = pad[1:-1, 1:-1]; F = pad[1:-1, 2:]
    G = pad[2:,   0:-2]; H = pad[2:,   1:-1]; I = pad[2:,   2:]
    def eq(x, y):
        return np.all(x == y, axis=2)
    valid = (~eq(B, H)) & (~eq(D, F))
    e0 = valid & eq(D, B)
    e2 = valid & eq(B, F)
    e6 = valid & eq(D, H)
    e8 = valid & eq(H, F)
    e1 = valid & ((eq(D, B) & (~eq(E, C))) | (eq(B, F) & (~eq(E, A))))
    e3 = valid & ((eq(D, B) & (~eq(E, G))) | (eq(D, H) & (~eq(E, A))))
    e5 = valid & ((eq(B, F) & (~eq(E, I))) | (eq(H, F) & (~eq(E, C))))
    e7 = valid & ((eq(D, H) & (~eq(E, I))) | (eq(H, F) & (~eq(E, G))))
    out[0::3, 0::3] = np.where(e0[..., None], D, E)
    out[0::3, 1::3] = np.where(e1[..., None], B, E)
    out[0::3, 2::3] = np.where(e2[..., None], F, E)
    out[1::3, 0::3] = np.where(e3[..., None], D, E)
    out[1::3, 2::3] = np.where(e5[..., None], F, E)
    out[2::3, 0::3] = np.where(e6[..., None], D, E)
    out[2::3, 1::3] = np.where(e7[..., None], H, E)
    out[2::3, 2::3] = np.where(e8[..., None], F, E)
    return out


parts: dict[str, tuple[np.ndarray, np.ndarray, list[int]]] = {}
for name, meta in manifest["parts"].items():
    arr = np.array(Image.open(PARTS_DIR / meta["file"]).convert("RGBA"))
    parts[name] = (arr, scale3x(arr), meta["bbox"])


def blit_integer(dst: np.ndarray, name: str, dx: int, dy: int):
    arr, _, bbox = parts[name]
    x0, y0, x1, y1 = bbox
    if x1 < x0 or y1 < y0:
        return
    sub = arr[y0:y1+1, x0:x1+1]
    tx0 = x0 + dx
    ty0 = y0 + dy
    tx1 = tx0 + sub.shape[1]
    ty1 = ty0 + sub.shape[0]
    cx0, cy0 = max(0, tx0), max(0, ty0)
    cx1, cy1 = min(CAN_W, tx1), min(CAN_H, ty1)
    if cx0 >= cx1 or cy0 >= cy1:
        return
    src_crop = sub[cy0 - ty0:cy1 - ty0, cx0 - tx0:cx1 - tx0]
    op = src_crop[..., 3] >= 128
    dst_crop = dst[cy0:cy1, cx0:cx1]
    dst_crop[op] = src_crop[op]


def blit_rotsprite(dst: np.ndarray, name: str, m: np.ndarray):
    arr, arr3, bbox = parts[name]
    x0, y0, x1, y1 = bbox
    if x1 <= x0 and y1 <= y0 and arr[y0, x0, 3] == 0:
        return
    corners = np.array([
        [x0 - 1, y0 - 1, 1.0], [x1 + 2, y0 - 1, 1.0],
        [x0 - 1, y1 + 2, 1.0], [x1 + 2, y1 + 2, 1.0],
    ], dtype=np.float64)
    tc = (m @ corners.T).T
    dx0 = max(0, int(math.floor(tc[:, 0].min())) - 1)
    dx1 = min(CAN_W - 1, int(math.ceil(tc[:, 0].max())) + 1)
    dy0 = max(0, int(math.floor(tc[:, 1].min())) - 1)
    dy1 = min(CAN_H - 1, int(math.ceil(tc[:, 1].max())) + 1)
    if dx0 > dx1 or dy0 > dy1:
        return
    inv = np.linalg.inv(m)
    gx, gy = np.meshgrid(
        np.arange(dx0, dx1 + 1, dtype=np.float64) + 0.5,
        np.arange(dy0, dy1 + 1, dtype=np.float64) + 0.5,
    )
    sx = inv[0, 0] * gx + inv[0, 1] * gy + inv[0, 2]
    sy = inv[1, 0] * gx + inv[1, 1] * gy + inv[1, 2]
    ix = np.floor(sx * 3.0).astype(np.int32)
    iy = np.floor(sy * 3.0).astype(np.int32)
    h3, w3 = arr3.shape[:2]
    valid = (ix >= 0) & (ix < w3) & (iy >= 0) & (iy < h3)
    px = np.zeros((dy1 - dy0 + 1, dx1 - dx0 + 1, 4), dtype=np.uint8)
    px[valid] = arr3[iy[valid], ix[valid]]
    op = px[..., 3] >= 128
    sub = dst[dy0:dy1 + 1, dx0:dx1 + 1]
    sub[op] = px[op]


def render_ik_frame(
    hip_dy: float,
    ank_l_target: tuple[float, float],
    foot_l_deg: float,
    ank_r_target: tuple[float, float],
    foot_r_deg: float,
    torso_dx_px: int = 0,
    head_dx_px: int = 0,
    head_dy_px: int = 0,
    helmet_dy_px: int = 0,
    sh_l_deg: float = 0.0,
    el_l_deg: float = 0.0,
    gun_dx_px: int = 0,
    gun_dy_px: int = 0,
    blink: bool = False,
) -> np.ndarray:
    dst = np.zeros((CAN_H, CAN_W, 4), dtype=np.uint8)

    pel_dx = int(round(OFF_X))
    pel_dy = int(round(OFF_Y + hip_dy))
    tor_dx = pel_dx + torso_dx_px
    tor_dy = pel_dy

    m_pelvis_l = mat_translate(OFF_X + 2.5, OFF_Y + hip_dy)
    m_pelvis_r = mat_translate(OFF_X - 2.5, OFF_Y + hip_dy)

    th_l_deg, kn_l_deg = solve_leg_ik_exact(PIV, m_pelvis_l, "L", ank_l_target, knee_left=False)
    th_r_deg, kn_r_deg = solve_leg_ik_exact(PIV, m_pelvis_r, "R", ank_r_target, knee_left=False)

    m_th_r = m_pelvis_r @ mat_pivot(tuple(PIV["Hip_R"]), th_r_deg)
    m_sh_r = m_th_r @ mat_pivot(tuple(PIV["Knee_R"]), kn_r_deg)
    ank_r_w = transform_pt(m_sh_r, tuple(PIV["Ankle_R"]))
    m_bt_r = mat_translate(ank_r_w[0] - PIV["Ankle_R"][0], ank_r_w[1] - PIV["Ankle_R"][1]) @ mat_pivot(tuple(PIV["Ankle_R"]), foot_r_deg)

    m_th_l = m_pelvis_l @ mat_pivot(tuple(PIV["Hip_L"]), th_l_deg)
    m_sh_l = m_th_l @ mat_pivot(tuple(PIV["Knee_L"]), kn_l_deg)
    ank_l_w = transform_pt(m_sh_l, tuple(PIV["Ankle_L"]))
    m_bt_l = mat_translate(ank_l_w[0] - PIV["Ankle_L"][0], ank_l_w[1] - PIV["Ankle_L"][1]) @ mat_pivot(tuple(PIV["Ankle_L"]), foot_l_deg)

    # Near arm contrapposto swing (pivots cleanly from Shoulder_L -> Elbow_L while keeping Thompson & Head 0-deg crisp!)
    m_torso_arm = mat_translate(float(tor_dx), float(tor_dy))
    m_al_u = m_torso_arm @ mat_pivot(tuple(PIV["Shoulder_L"]), sh_l_deg)
    m_al_f = m_al_u @ mat_pivot(tuple(PIV["Elbow_L"]), el_l_deg)
    wrist_w = transform_pt(m_al_f, tuple(PIV["Wrist_L"]))
    # Keep Thompson & Hands locked smoothly to the real moving trigger wrist (integer snapped = zero barrel shimmer!)
    wx_delta = int(round(wrist_w[0] - (tor_dx + PIV["Wrist_L"][0])))
    wy_delta = int(round(wrist_w[1] - (tor_dy + PIV["Wrist_L"][1])))
    gx = tor_dx + wx_delta + gun_dx_px
    gy = tor_dy + wy_delta + gun_dy_px

    # 1. Far arm cuff (tracks gun foregrip cleanly)
    blit_integer(dst, "ArmR_Forearm", gx, gy)

    # 2. Far Leg (Boot under bloused Shin!)
    blit_rotsprite(dst, "Boot_R", m_bt_r)
    blit_rotsprite(dst, "Shin_R", m_sh_r)
    blit_rotsprite(dst, "Thigh_R", m_th_r)

    # 3. Near Leg (Boot under bloused Shin!)
    blit_rotsprite(dst, "Boot_L", m_bt_l)
    blit_rotsprite(dst, "Shin_L", m_sh_l)
    blit_rotsprite(dst, "Thigh_L", m_th_l)

    # 4. Pelvis & Torso (subtle 1px forward lean on stride!)
    blit_integer(dst, "Pelvis_Waist", pel_dx, pel_dy)
    blit_integer(dst, "Jacket_Torso", tor_dx, tor_dy)

    # 5. Head + Helmet with independent 1-frame inertia lag!
    hx, hy = tor_dx + head_dx_px, tor_dy + head_dy_px
    blit_integer(dst, "Head_Base", hx, hy)
    blit_integer(dst, "Brow", hx, hy)
    if blink:
        blit_integer(dst, "Eye_Closed", hx, hy)
    else:
        blit_integer(dst, "Eye_Sclera", hx, hy)
        blit_integer(dst, "Eye_Pupil", hx, hy)
    blit_integer(dst, "Mouth_Neutral", hx, hy)
    blit_integer(dst, "Helmet", hx, hy + helmet_dy_px)

    # 6. Thompson SMG + Far Hand + Articulated Near Arm + Trigger Hand!
    blit_integer(dst, "Thompson_SMG", gx, gy)
    blit_integer(dst, "Hand_R", gx, gy)
    blit_rotsprite(dst, "ArmL_Upper", m_al_u)
    blit_rotsprite(dst, "ArmL_Forearm", m_al_f)
    blit_integer(dst, "Hand_L", gx, gy)

    return dst


# =========================================================================
# A. KIMODO SOMA-77 3D MOCAP -> FULL BODY (LEGS + CHEST + HEAD + ARM SWING!)
# =========================================================================
kimodo_path = Path(r"F:\PixelRigLab\PixelMotionStudio\motions\kimodo_a_tired_person_walks_slowly_forward_with_69929.json")
kdata = json.loads(kimodo_path.read_text())
jnames = kdata["joint_names"]
joints = np.array(kdata["joints"], dtype=np.float64)
i_hip = jnames.index("Hips")
i_ch  = jnames.index("Chest")
i_hd  = jnames.index("Head")
i_ls  = jnames.index("LeftShoulder")
i_rs  = jnames.index("RightShoulder")
i_ll  = jnames.index("LeftLeg")
i_lf  = jnames.index("LeftFoot")
i_rl  = jnames.index("RightLeg")
i_rf  = jnames.index("RightFoot")

l_leg_2d = 28.0
l_leg_3d = float(np.median(np.linalg.norm(joints[:, i_ll] - joints[:, i_lf], axis=-1)))
px_per_m = l_leg_2d / max(l_leg_3d, 0.3)

sl = slice(18, 82)
hip_y_vals = joints[sl, i_hip, 1]
hip_y_med = float(np.median(hip_y_vals))
hip_y_amp = max(float(np.percentile(hip_y_vals, 95) - np.percentile(hip_y_vals, 5)), 0.015)

chest_lean_vals = joints[sl, i_ch, 2] - joints[sl, i_hip, 2]
chest_lean_med = float(np.median(chest_lean_vals))
sh_twist_vals = joints[sl, i_ls, 2] - joints[sl, i_rs, 2]
sh_twist_med = float(np.median(sh_twist_vals))

foot_y_floor = float(np.percentile(np.concatenate([joints[sl, i_lf, 1], joints[sl, i_rf, 1]]), 10.0))
z_all = np.concatenate([joints[sl, i_lf, 2] - joints[sl, i_hip, 2], joints[sl, i_rf, 2] - joints[sl, i_hip, 2]])
z_center = float(np.median(z_all))

kimodo_frames: list[np.ndarray] = []
sample_k_idx = list(range(18, 82, 2))  # 32 frames @ 15fps
hip_dy_hist: list[float] = []

for k_i, t in enumerate(sample_k_idx):
    # Normalize & amplify real Kimodo 3D hip height so the walk bounce actually reads (~3px crisp arc!)
    hip_norm = -(joints[t, i_hip, 1] - hip_y_med) / (hip_y_amp * 0.5)  # + = down, - = up
    hip_dy = max(-1.2, min(2.4, hip_norm * 1.65 + 0.55))
    hip_dy_hist.append(hip_dy)

    # Real 3D foot targets
    lz = ((joints[t, i_lf, 2] - joints[t, i_hip, 2]) - z_center) * px_per_m * 1.45
    rz = ((joints[t, i_rf, 2] - joints[t, i_hip, 2]) - z_center) * px_per_m * 1.45
    ly_lift = max(0.0, (joints[t, i_lf, 1] - foot_y_floor) * px_per_m * 1.55)
    ry_lift = max(0.0, (joints[t, i_rf, 1] - foot_y_floor) * px_per_m * 1.55)

    l_grounded = ly_lift < 1.2
    r_grounded = ry_lift < 1.2
    ank_l = (PELVIS_CENTER_X + lz, ANKLE_FLOOR_Y if l_grounded else ANKLE_FLOOR_Y - min(6.5, ly_lift))
    ank_r = (PELVIS_CENTER_X + rz, ANKLE_FLOOR_Y if r_grounded else ANKLE_FLOOR_Y - min(6.5, ry_lift))

    def calc_foot_deg(grounded: bool, z_px: float, lift_px: float) -> float:
        if grounded:
            return 0.0
        if z_px < -1.5:
            return min(16.0, lift_px * 2.5)
        elif z_px > 2.0:
            return max(-10.0, -lift_px * 1.5)
        return 4.0

    # Real Kimodo Upper-Body Drive (Chest lean + Shoulder contrapposto + 1-frame Head/Helmet/Gun inertia!)
    lean_px = int(round(np.clip((joints[t, i_ch, 2] - joints[t, i_hip, 2] - chest_lean_med) * px_per_m * 1.2, -1.0, 1.0)))
    # Contrapposto shoulder/elbow drive from Kimodo 3D torso twist + opposing leg phase!
    sh_twist = (joints[t, i_ls, 2] - joints[t, i_rs, 2]) - sh_twist_med
    contra = float(np.clip(-sh_twist * 14.0 + (lz - rz) * 0.28, -6.5, 6.5))
    sh_l_deg = contra
    el_l_deg = -contra * 0.65  # Elbow counter-flexes so trigger hand glides horizontally cleanly!

    prev_dy = hip_dy_hist[max(0, k_i - 1)]
    prev2_dy = hip_dy_hist[max(0, k_i - 2)]
    head_dy = int(round((prev_dy - hip_dy) * 0.65))
    helmet_dy = int(round((prev2_dy - prev_dy) * 0.55))
    gun_dy = int(round(np.clip((prev_dy - hip_dy) * 0.85, -1.0, 1.0)))

    kimodo_frames.append(render_ik_frame(
        hip_dy=hip_dy,
        ank_l_target=ank_l, foot_l_deg=calc_foot_deg(l_grounded, lz, ly_lift),
        ank_r_target=ank_r, foot_r_deg=calc_foot_deg(r_grounded, rz, ry_lift),
        torso_dx_px=lean_px,
        head_dx_px=lean_px,
        head_dy_px=head_dy,
        helmet_dy_px=helmet_dy,
        sh_l_deg=sh_l_deg,
        el_l_deg=el_l_deg,
        gun_dy_px=gun_dy,
        blink=(k_i in (24, 25)),
    ))


# =========================================================================
# B. PROGRAMMATIC 8-FRAME CLASSIC PIXEL WALK (ENHANCED CONTRAPPOSTO!)
# =========================================================================
# (hip_dy, near_x, near_lift, near_fdeg, far_x, far_lift, far_fdeg, tor_dx, sh_l_deg, el_l_deg, gun_dy, head_dy, helm_dy)
WALK_8_KEYS = [
    # F0: CONTACT (Near foot forward +8.5 -> Near shoulder pulls back +5 deg contrapposto!)
    ( 1.0,  +8.5, 0.8,  -7.0,  -8.5, 1.8, +14.0,  0, +5.0, -3.5,  0,  0,  0),
    # F1: DOWN / ABSORB (Hip drops LOWEST +2.0, gun & head dip with 1-frame weight!)
    ( 2.0,  +3.5, 0.0,   0.0,  -5.5, 4.2, +15.0, +1, +2.5, -1.5, +1, +1,  0),
    # F2: PASSING (Near leg vertical flat, body rises, helmet settles +1 lag!)
    ( 0.0,  -2.5, 0.0,   0.0,  +1.5, 5.2,  +5.0,  0, -2.0, +1.5,  0,  0, +1),
    # F3: UP / HIGH POINT (Hip HIGHEST -1.0, near shoulder swings slightly forward -5 deg!)
    (-1.0,  -7.5, 0.8,  +8.0,  +7.0, 2.5,  -7.0,  0, -5.0, +3.5, -1,  0,  0),
    # F4: CONTACT (Mirror: Far foot forward +8.5, Near shoulder forward -4.5 deg!)
    ( 1.0,  -8.5, 1.8, +14.0,  +8.5, 0.8,  -7.0,  0, -4.5, +3.0,  0,  0,  0),
    # F5: DOWN / ABSORB (Mirror: Hip drops LOWEST +2.0, weight dip!)
    ( 2.0,  -5.5, 4.2, +15.0,  +3.5, 0.0,   0.0, +1, -2.0, +1.5, +1, +1,  0),
    # F6: PASSING (Mirror: Far leg vertical flat, near knee passes forward!)
    ( 0.0,  +1.5, 5.2,  +5.0,  -2.5, 0.0,   0.0,  0, +2.5, -1.5,  0,  0, +1),
    # F7: UP / HIGH POINT (Mirror: Hip HIGHEST -1.0!)
    (-1.0,  +7.0, 2.5,  -7.0,  -7.5, 0.8,  +8.0,  0, +5.0, -3.5, -1,  0,  0),
]

pixel8_frames: list[np.ndarray] = []
for fi, (hdy, nx, nl, nf, fx, fl, ff, tdx, shl, ell, gdy, hdy_p, hlm_p) in enumerate(WALK_8_KEYS):
    pixel8_frames.append(render_ik_frame(
        hip_dy=hdy,
        ank_l_target=(PELVIS_CENTER_X + nx, ANKLE_FLOOR_Y - nl), foot_l_deg=nf,
        ank_r_target=(PELVIS_CENTER_X + fx, ANKLE_FLOOR_Y - fl), foot_r_deg=ff,
        torso_dx_px=tdx,
        head_dx_px=tdx,
        head_dy_px=hdy_p,
        helmet_dy_px=hlm_p,
        sh_l_deg=shl,
        el_l_deg=ell,
        gun_dy_px=gdy,
        blink=False,
    ))


def save_gif(path: Path, frames: list[np.ndarray], fps: int, scale: int = 4):
    im_s = [Image.fromarray(f, "RGBA").resize((f.shape[1] * scale, f.shape[0] * scale), Image.NEAREST) for f in frames]
    im_s[0].save(path, save_all=True, append_images=im_s[1:], duration=int(round(1000 / fps)), loop=0, disposal=2)


save_gif(OUT_GIFS / "soldier_side_kimodo_ik_4x.gif", kimodo_frames, fps=15, scale=4)
save_gif(OUT_GIFS / "soldier_side_pixel8_4x.gif", pixel8_frames, fps=10, scale=4)

# Also save crisp 1x spritesheet for Pixel8!
strip8 = Image.new("RGBA", (CAN_W * len(pixel8_frames), CAN_H), (0, 0, 0, 0))
for i, arr in enumerate(pixel8_frames):
    strip8.paste(Image.fromarray(arr, "RGBA"), (i * CAN_W, 0))
strip8.save(OUT_SHEETS / "soldier_side_pixel8_spritesheet_1x.png")

PW, PH = CAN_W * 4, CAN_H * 4
HEADER = 28
COMP_W, COMP_H = PW * 2 + 12, PH + HEADER
yy_c, xx_c = np.indices((PH, PW))
g = ((xx_c // 16) + (yy_c // 16)) % 2
chk_bg = Image.fromarray(np.repeat(np.where(g[..., None] == 0, 232, 212).astype(np.uint8), 3, axis=2))

comp_frames: list[Image.Image] = []
floor_y_4x = int(round(BOOT_SOLE_Y * 4)) + HEADER
for i in range(32):
    f_left = Image.fromarray(kimodo_frames[i % len(kimodo_frames)], "RGBA").resize((PW, PH), Image.NEAREST)
    p8_idx = int((i * 0.75)) % len(pixel8_frames)
    f_right = Image.fromarray(pixel8_frames[p8_idx], "RGBA").resize((PW, PH), Image.NEAREST)

    frame = Image.new("RGB", (COMP_W, COMP_H), (26, 28, 34))
    left_tile = chk_bg.copy()
    left_tile.paste(f_left, (0, 0), f_left)
    right_tile = chk_bg.copy()
    right_tile.paste(f_right, (0, 0), f_right)
    frame.paste(left_tile, (0, HEADER))
    frame.paste(right_tile, (PW + 12, HEADER))

    draw = ImageDraw.Draw(frame)
    draw.text((10, 7), "A) KIMODO 3D MOCAP + FULL-BODY UPPER DRIVE", fill=(120, 235, 180))
    draw.text((PW + 22, 7), "B) 8-FRAME PIXEL WALK + CONTRAPPOSTO WEIGHT", fill=(255, 215, 110))
    draw.line([(0, floor_y_4x), (PW, floor_y_4x)], fill=(210, 70, 70), width=2)
    draw.line([(PW + 12, floor_y_4x), (COMP_W, floor_y_4x)], fill=(210, 70, 70), width=2)
    comp_frames.append(frame)

comp_gif = OUT_GIFS / "compare_kimodo_vs_pixel8_4x.gif"
comp_frames[0].save(comp_gif, save_all=True, append_images=comp_frames[1:], duration=67, loop=0)

sc = 3
tw, th = CAN_W * sc, CAN_H * sc
pad, lh = 8, 20
sheet = Image.new("RGB", (8 * (tw + pad) + pad, 2 * (th + lh + pad) + pad), (28, 30, 36))
draw = ImageDraw.Draw(sheet)
yy_s, xx_s = np.indices((th, tw))
gs = ((xx_s // 8) + (yy_s // 8)) % 2
chk_s = Image.fromarray(np.repeat(np.where(gs[..., None] == 0, 230, 206).astype(np.uint8), 3, axis=2))
k_pick = [0, 4, 8, 12, 16, 20, 24, 28]
for col in range(8):
    for row, (lbl_p, arr_f) in enumerate([
        (f"Kimodo F{k_pick[col]:02d}", kimodo_frames[k_pick[col]]),
        (f"Pixel8 F{col:02d}", pixel8_frames[col]),
    ]):
        x = pad + col * (tw + pad)
        y = pad + row * (th + lh + pad)
        chk = chk_s.copy()
        up = Image.fromarray(arr_f, "RGBA").resize((tw, th), Image.NEAREST)
        chk.paste(up, (0, 0), up)
        sheet.paste(chk, (x, y))
        fy_s = y + int(round(BOOT_SOLE_Y * sc))
        draw.line([(x, fy_s), (x + tw, fy_s)], fill=(210, 70, 70), width=1)
        draw.text((x + 4, y + th + 3), lbl_p, fill=(240, 240, 240))

sheet.save(OUT_SHEETS / "audit_compare_kimodo_vs_pixel8.png")
print("Saved v2 compare_kimodo_vs_pixel8_4x.gif + audit_compare_kimodo_vs_pixel8.png!")
