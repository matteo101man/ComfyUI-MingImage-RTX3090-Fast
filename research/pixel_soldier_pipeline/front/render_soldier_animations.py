#!/usr/bin/env python3
"""
Render crisp Scale3x RotSprite 1x/4x transparent GIFs and keyframe audit sheets
for the 27-part Ming-Image [Ultra Fast TaylorSeer] WWII American Soldier rig:
  1. Tactical Ready Idle (breathing, eye blink, subtle Thompson sway)
  2. Full-Body Patrol Walk (hips, thighs, knees, ankles/boots, arms/elbows, Thompson bob)
  3. M1A1 Thompson 3-Round Burst Fire (kickback recoil, elbow brace, pixel muzzle flash!)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

LAB = Path(__file__).resolve().parent.parent
PARTS_DIR = LAB / "parts"
GIFS_DIR = LAB / "gifs"
SHEETS_DIR = LAB / "sheets"
GIFS_DIR.mkdir(parents=True, exist_ok=True)
SHEETS_DIR.mkdir(parents=True, exist_ok=True)

manifest = json.loads((LAB / "rig_manifest.json").read_text())
pal_meta = json.loads((LAB / "assets" / "palette.json").read_text())
PIV = {k: np.array(v, dtype=np.float32) for k, v in manifest["pivots"].items()}
SRC_W, SRC_H = int(manifest["width"]), int(manifest["height"])

# Canvas with generous margin for stride & muzzle flash
CAN_W, CAN_H = 88, 136
OFF_X, OFF_Y = 16.0, 12.0


def scale3x(arr: np.ndarray) -> np.ndarray:
    """AdvMAME Scale3x (EPX3x) edge-preserving pixel-art upscaler for crisp RotSprite."""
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


def mat_translate(tx: float, ty: float) -> np.ndarray:
    return np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float32)


def mat_pivot(p: np.ndarray, deg: float, tx: float = 0.0, ty: float = 0.0) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    px, py = float(p[0]), float(p[1])
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return mat_translate(px + tx, py + ty) @ rot @ mat_translate(-px, -py)


def transform_pt(m: np.ndarray, p: np.ndarray) -> np.ndarray:
    v = m @ np.array([float(p[0]), float(p[1]), 1.0], dtype=np.float32)
    return v[:2]


parts: dict[str, tuple[np.ndarray, np.ndarray, list[int]]] = {}
for name, meta in manifest["parts"].items():
    arr = np.array(Image.open(PARTS_DIR / meta["file"]).convert("RGBA"))
    parts[name] = (arr, scale3x(arr), meta["bbox"])


def blit_rotsprite(dst: np.ndarray, name: str, m: np.ndarray):
    arr, arr3, bbox = parts[name]
    x0, y0, x1, y1 = bbox
    if x1 <= x0 and y1 <= y0 and arr[y0, x0, 3] == 0:
        return
    corners = np.array([
        [x0 - 1, y0 - 1, 1.0],
        [x1 + 2, y0 - 1, 1.0],
        [x0 - 1, y1 + 2, 1.0],
        [x1 + 2, y1 + 2, 1.0],
    ], dtype=np.float32)
    tc = (m @ corners.T).T
    dx0 = max(0, int(math.floor(tc[:, 0].min())) - 1)
    dx1 = min(CAN_W - 1, int(math.ceil(tc[:, 0].max())) + 1)
    dy0 = max(0, int(math.floor(tc[:, 1].min())) - 1)
    dy1 = min(CAN_H - 1, int(math.ceil(tc[:, 1].max())) + 1)
    if dx0 > dx1 or dy0 > dy1:
        return
    inv = np.linalg.inv(m)
    gx, gy = np.meshgrid(
        np.arange(dx0, dx1 + 1, dtype=np.float32) + 0.5,
        np.arange(dy0, dy1 + 1, dtype=np.float32) + 0.5,
    )
    sx = inv[0, 0] * gx + inv[0, 1] * gy + inv[0, 2]
    sy = inv[1, 0] * gx + inv[1, 1] * gy + inv[1, 2]
    # Sample from 3x Scale3x buffer
    ix = np.floor(sx * 3.0).astype(np.int32)
    iy = np.floor(sy * 3.0).astype(np.int32)
    h3, w3 = arr3.shape[:2]
    valid = (ix >= 0) & (ix < w3) & (iy >= 0) & (iy < h3)
    px = np.zeros((dy1 - dy0 + 1, dx1 - dx0 + 1, 4), dtype=np.uint8)
    px[valid] = arr3[iy[valid], ix[valid]]
    op = px[..., 3] >= 128
    sub = dst[dy0:dy1 + 1, dx0:dx1 + 1]
    sub[op] = px[op]


def draw_muzzle_flash(dst: np.ndarray, pos: np.ndarray, stage: int):
    """Crisp pixel-art Thompson muzzle flash + tiny ejecting brass casing."""
    if stage <= 0:
        return
    mx, my = int(round(float(pos[0]))), int(round(float(pos[1])))
    C_CORE   = (255, 255, 230, 255)
    C_YELLOW = (255, 214,  70, 255)
    C_ORANGE = (232, 114,  34, 255)
    C_SMOKE  = (185, 185, 190, 255)

    def put(x, y, col):
        if 0 <= x < CAN_W and 0 <= y < CAN_H:
            dst[y, x] = col

    if stage == 1:  # Bright star burst
        for dx, dy in [(0, 0), (1, 0), (2, 1), (1, 1), (2, 0), (3, 1)]:
            put(mx + dx, my + dy, C_CORE)
        for dx, dy in [(-1, 0), (1, -1), (2, -1), (3, 0), (4, 1), (5, 2), (1, 2), (2, 2), (3, 2), (0, 1)]:
            put(mx + dx, my + dy, C_YELLOW)
        for dx, dy in [(2, -2), (4, 0), (6, 2), (7, 2), (3, 3), (0, 2), (5, 3)]:
            put(mx + dx, my + dy, C_ORANGE)
    elif stage == 2:  # Expanding orange plume + smoke puff
        for dx, dy in [(1, 0), (2, 1), (3, 1)]:
            put(mx + dx, my + dy, C_YELLOW)
        for dx, dy in [(0, 0), (3, 0), (4, 1), (5, 2), (2, 2), (4, 2)]:
            put(mx + dx, my + dy, C_ORANGE)
        for dx, dy in [(4, -1), (6, 1), (7, 3)]:
            put(mx + dx, my + dy, C_SMOKE)


def render_pose(p: dict) -> np.ndarray:
    dst = np.zeros((CAN_H, CAN_W, 4), dtype=np.uint8)
    m_root   = mat_translate(OFF_X + p.get("root_dx", 0.0), OFF_Y + p.get("root_dy", 0.0))
    m_pelvis = m_root @ mat_pivot(PIV["Pelvis"], p.get("pelvis_rot", 0.0))
    m_torso  = m_pelvis @ mat_pivot(PIV["Torso"], p.get("torso_rot", 0.0))
    m_head   = m_torso @ mat_pivot(PIV["Head"], p.get("head_rot", 0.0))
    m_helmet = m_head @ mat_pivot(PIV["Helmet"], p.get("helmet_rot", 0.0))

    # Legs (Hip -> Knee -> Ankle with foot angle)
    m_th_l = m_pelvis @ mat_pivot(PIV["Hip_L"], p.get("hip_l", 0.0))
    m_sh_l = m_th_l @ mat_pivot(PIV["Knee_L"], p.get("knee_l", 0.0))
    ank_l_w = transform_pt(m_sh_l, PIV["Ankle_L"])
    m_bt_l = mat_translate(ank_l_w[0] - PIV["Ankle_L"][0], ank_l_w[1] - PIV["Ankle_L"][1]) @ mat_pivot(PIV["Ankle_L"], p.get("foot_l", 0.0))

    m_th_r = m_pelvis @ mat_pivot(PIV["Hip_R"], p.get("hip_r", 0.0))
    m_sh_r = m_th_r @ mat_pivot(PIV["Knee_R"], p.get("knee_r", 0.0))
    ank_r_w = transform_pt(m_sh_r, PIV["Ankle_R"])
    m_bt_r = mat_translate(ank_r_w[0] - PIV["Ankle_R"][0], ank_r_w[1] - PIV["Ankle_R"][1]) @ mat_pivot(PIV["Ankle_R"], p.get("foot_r", 0.0))

    # Arms + Thompson SMG
    m_ar_u = m_torso @ mat_pivot(PIV["Shoulder_R"], p.get("sh_r", 0.0))
    m_ar_f = m_ar_u @ mat_pivot(PIV["Elbow_R"], p.get("el_r", 0.0))
    m_hd_r = m_ar_f @ mat_pivot(PIV["Wrist_R"], p.get("wr_r", 0.0))

    m_al_u = m_torso @ mat_pivot(PIV["Shoulder_L"], p.get("sh_l", 0.0))
    m_al_f = m_al_u @ mat_pivot(PIV["Elbow_L"], p.get("el_l", 0.0))
    m_hd_l = m_al_f @ mat_pivot(PIV["Wrist_L"], p.get("wr_l", 0.0))

    gun_dx = p.get("gun_dx", 0.0)
    gun_dy = p.get("gun_dy", 0.0)
    gun_deg = p.get("gun_deg", 0.0)
    m_gun = m_torso @ mat_pivot(PIV["Weapon_Grip"], gun_deg, gun_dx, gun_dy)

    # Shift hands subtly with gun recoil so trigger & foregrip grips stay locked!
    m_hd_l_eff = mat_translate(gun_dx * 0.75, gun_dy * 0.75) @ m_hd_l
    m_hd_r_eff = mat_translate(gun_dx * 0.85, gun_dy * 0.85) @ m_hd_r

    # Back-to-front draw order
    blit_rotsprite(dst, "ArmR_Upper", m_ar_u)
    blit_rotsprite(dst, "ArmR_Forearm", m_ar_f)

    # Swap leg depth cleanly depending on stride
    if p.get("leg_l_front", True):
        blit_rotsprite(dst, "Thigh_R", m_th_r)
        blit_rotsprite(dst, "Shin_R", m_sh_r)
        blit_rotsprite(dst, "Boot_R", m_bt_r)
        blit_rotsprite(dst, "Thigh_L", m_th_l)
        blit_rotsprite(dst, "Shin_L", m_sh_l)
        blit_rotsprite(dst, "Boot_L", m_bt_l)
    else:
        blit_rotsprite(dst, "Thigh_L", m_th_l)
        blit_rotsprite(dst, "Shin_L", m_sh_l)
        blit_rotsprite(dst, "Boot_L", m_bt_l)
        blit_rotsprite(dst, "Thigh_R", m_th_r)
        blit_rotsprite(dst, "Shin_R", m_sh_r)
        blit_rotsprite(dst, "Boot_R", m_bt_r)

    blit_rotsprite(dst, "Pelvis_Waist", m_pelvis)
    blit_rotsprite(dst, "Jacket_Torso", m_torso)
    blit_rotsprite(dst, "Head_Base", m_head)
    blit_rotsprite(dst, "Brow_L", m_head)
    blit_rotsprite(dst, "Brow_R", m_head)
    if p.get("blink", False):
        blit_rotsprite(dst, "Eye_Closed_L", m_head)
        blit_rotsprite(dst, "Eye_Closed_R", m_head)
    else:
        blit_rotsprite(dst, "Eye_Sclera_L", m_head)
        blit_rotsprite(dst, "Eye_Pupil_L", m_head)
        blit_rotsprite(dst, "Eye_Sclera_R", m_head)
        blit_rotsprite(dst, "Eye_Pupil_R", m_head)
    blit_rotsprite(dst, "Mouth_Shout" if p.get("shout", False) else "Mouth_Neutral", m_head)
    blit_rotsprite(dst, "Helmet", m_helmet)

    blit_rotsprite(dst, "ArmL_Upper", m_al_u)
    blit_rotsprite(dst, "ArmL_Forearm", m_al_f)
    blit_rotsprite(dst, "Thompson_SMG", m_gun)
    blit_rotsprite(dst, "Hand_R", m_hd_r_eff)
    blit_rotsprite(dst, "Hand_L", m_hd_l_eff)

    if p.get("flash", 0) > 0:
        muzzle_w = transform_pt(m_gun, np.array([50.5, 58.0], dtype=np.float32))
        draw_muzzle_flash(dst, muzzle_w, p["flash"])

    return dst


def save_gif_and_sheet(name: str, frames: list[np.ndarray], fps: int, sample_indices: list[int]):
    dur_ms = int(round(1000 / fps))
    im_1x = [Image.fromarray(f, "RGBA") for f in frames]
    im_4x = [im.resize((CAN_W * 4, CAN_H * 4), Image.NEAREST) for im in im_1x]

    im_1x[0].save(
        GIFS_DIR / f"soldier_{name}_1x.gif",
        save_all=True, append_images=im_1x[1:], duration=dur_ms, loop=0, disposal=2,
    )
    im_4x[0].save(
        GIFS_DIR / f"soldier_{name}_4x.gif",
        save_all=True, append_images=im_4x[1:], duration=dur_ms, loop=0, disposal=2,
    )

    # Lossless 1x horizontal spritesheet
    strip = Image.new("RGBA", (CAN_W * len(frames), CAN_H), (0, 0, 0, 0))
    for i, im in enumerate(im_1x):
        strip.paste(im, (i * CAN_W, 0))
    strip.save(SHEETS_DIR / f"soldier_{name}_spritesheet_1x.png")

    # 3x keyframe contact sheet on checkerboard for crisp visual audit
    sc = 3
    tw, th = CAN_W * sc, CAN_H * sc
    pad, lh = 8, 20
    n = len(sample_indices)
    sheet = Image.new("RGB", (n * (tw + pad) + pad, th + lh + 2 * pad), (28, 30, 36))
    draw = ImageDraw.Draw(sheet)
    yy_c, xx_c = np.indices((th, tw))
    g = ((xx_c // 8) + (yy_c // 8)) % 2
    chk_base = Image.fromarray(np.repeat(np.where(g[..., None] == 0, 230, 206).astype(np.uint8), 3, axis=2))
    for k, fi in enumerate(sample_indices):
        x = pad + k * (tw + pad)
        chk = chk_base.copy()
        up = im_1x[fi].resize((tw, th), Image.NEAREST)
        chk.paste(up, (0, 0), up)
        sheet.paste(chk, (x, pad))
        draw.text((x + 4, pad + th + 3), f"{name} F{fi:02d}", fill=(240, 240, 240))
    sheet.save(SHEETS_DIR / f"audit_{name}_keyframes.png")
    print(f"Saved soldier_{name}_4x.gif ({len(frames)}f @ {fps}fps) + audit_{name}_keyframes.png")


# 1. Tactical Ready Idle (24 frames @ 12 fps)
idle_frames = []
for i in range(24):
    t = 2.0 * math.pi * i / 24.0
    breath = math.sin(t)
    idle_frames.append(render_pose({
        "root_dy": 0.45 * breath,
        "torso_rot": 0.8 * breath,
        "head_rot": -0.6 * breath,
        "helmet_rot": -0.4 * math.sin(t - 0.3),
        "sh_l": 1.2 * breath,
        "el_l": -1.5 * breath,
        "sh_r": -1.0 * breath,
        "el_r": 1.2 * breath,
        "gun_dy": 0.5 * breath,
        "gun_deg": 0.9 * breath,
        "blink": i in (18, 19),
    }))
save_gif_and_sheet("idle", idle_frames, fps=12, sample_indices=[0, 4, 8, 12, 16, 19, 22])

# 2. Full-Body Tactical Patrol Walk (24 frames @ 16 fps)
walk_frames = []
for i in range(24):
    ph = 2.0 * math.pi * i / 24.0
    s = math.sin(ph)
    c = math.cos(ph)
    # Facing viewer-right: negative hip angle swings leg forward (+X)
    hip_l = -22.0 * s
    knee_l = max(0.0, 26.0 * math.sin(ph - 0.55))
    foot_l = -8.0 * max(0.0, math.sin(ph + 0.4))

    hip_r = 22.0 * s
    knee_r = max(0.0, 26.0 * math.sin(ph + math.pi - 0.55))
    foot_r = -8.0 * max(0.0, math.sin(ph + math.pi + 0.4))

    bob = -2.0 * abs(s)
    walk_frames.append(render_pose({
        "root_dy": bob,
        "pelvis_rot": 2.2 * c,
        "torso_rot": 3.5 + 1.8 * c,
        "head_rot": -2.0 - 1.2 * c,
        "helmet_rot": -1.0 * math.cos(ph - 0.3),
        "hip_l": hip_l, "knee_l": knee_l, "foot_l": foot_l,
        "hip_r": hip_r, "knee_r": knee_r, "foot_r": foot_r,
        "sh_l": 4.0 * c, "el_l": -3.0 * c,
        "sh_r": -3.5 * c, "el_r": 2.5 * c,
        "gun_dx": 0.8 * c,
        "gun_dy": 0.6 * math.sin(2.0 * ph),
        "gun_deg": 2.5 * c,
        "leg_l_front": s >= 0,
        "blink": i in (20, 21),
    }))
save_gif_and_sheet("walk", walk_frames, fps=16, sample_indices=[0, 3, 6, 9, 12, 15, 18, 21])

# 3. M1A1 Thompson 3-Round Burst Fire (18 frames @ 15 fps)
burst_frames = []
for i in range(18):
    # Shots on frames 3, 7, 11
    flash = 0
    recoil = 0.0
    if i in (3, 7, 11):
        flash = 1
        recoil = 1.0
    elif i in (4, 8, 12):
        flash = 2
        recoil = 0.55
    elif i in (5, 9, 13):
        recoil = 0.2
    aim_in = min(1.0, i / 2.0) if i < 14 else max(0.0, (17 - i) / 3.0)
    burst_frames.append(render_pose({
        "root_dx": -1.4 * recoil,
        "root_dy": 0.8 * aim_in + 0.5 * recoil,
        "torso_rot": 4.0 * aim_in - 3.5 * recoil,
        "head_rot": -2.5 * aim_in + 2.0 * recoil,
        "hip_l": 5.0 * aim_in, "knee_l": 8.0 * aim_in,
        "hip_r": -7.0 * aim_in, "knee_r": 6.0 * aim_in,
        "sh_l": -6.0 * aim_in - 5.0 * recoil,
        "el_l": 4.0 * aim_in + 7.0 * recoil,
        "sh_r": -5.0 * aim_in - 4.0 * recoil,
        "el_r": 3.0 * aim_in + 5.0 * recoil,
        "gun_dx": -2.2 * recoil,
        "gun_dy": -1.0 * aim_in - 0.8 * recoil,
        "gun_deg": -7.0 * aim_in - 4.5 * recoil,
        "shout": i in range(3, 13),
        "flash": flash,
    }))
save_gif_and_sheet("fire_burst", burst_frames, fps=15, sample_indices=[0, 2, 3, 4, 7, 8, 11, 15])
