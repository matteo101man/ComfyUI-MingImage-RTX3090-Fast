#!/usr/bin/env python3
"""
Build the complete 22-part pixel-exact side-profile articulated rig for the WWII American Soldier
directly from Ming-Image-0.2-Design-Layer [CK-INT8 + Ultra Fast TaylorSeer] snapped RGBA layers!
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

LAB = Path(__file__).resolve().parent.parent
MING = LAB / "ming_layers"
PARTS = LAB / "parts"
PARTS.mkdir(parents=True, exist_ok=True)

orig = np.array(Image.open(LAB / "assets" / "soldier_side_1x.png").convert("RGBA"))
H, W = orig.shape[:2]  # 118 x 56
yy, xx = np.indices((H, W))

def load_ming(name: str) -> np.ndarray:
    return np.array(Image.open(MING / f"ming_snapped_{name}.png").convert("RGBA"))

m_helmet   = load_ming("01_Helmet")
m_head     = load_ming("04_HeadBase")
m_thompson = load_ming("05_ThompsonSMG")
m_arms     = load_ming("06_ArmsHands")
m_torso_nl = load_ming("07_JacketTorso")   # Contains AI-inpainted torso + Near Rear Leg!
m_leg_far  = load_ming("08_TrousersBoots") # Already cleanly isolated Far Front Leg!

def keep_largest_cc(arr: np.ndarray) -> np.ndarray:
    op = arr[..., 3] > 0
    lbl, n = ndimage.label(op)
    if n <= 1:
        return arr.copy()
    counts = np.bincount(lbl.ravel())
    counts[0] = 0
    main = int(np.argmax(counts))
    out = arr.copy()
    out[lbl != main] = 0
    return out

def mask_rect(arr: np.ndarray, x0=0, y0=0, x1=W-1, y1=H-1) -> np.ndarray:
    out = np.zeros_like(arr)
    m = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
    out[m] = arr[m]
    return out

def pin_orig(part: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    out = part.copy()
    m = (out[..., 3] > 0) & (orig[..., 3] > 0)
    if mask is not None:
        m &= mask
    out[m] = orig[m]
    return out

def add_circle_cap(layer: np.ndarray, cx: float, cy: float, r: float, fill_rgba: tuple) -> np.ndarray:
    out = layer.copy()
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    inside = (d2 <= r * r) & (out[..., 3] == 0)
    out[inside] = fill_rgba
    return out

C_BLACK      = (0x00, 0x00, 0x00, 255)
C_WHITE      = (0xff, 0xff, 0xff, 255)
C_OLIVE_DARK = (0x3e, 0x40, 0x2b, 255)
C_OLIVE_MID  = (0x6a, 0x67, 0x4b, 255)
C_BOOT_DARK  = (0x53, 0x31, 0x22, 255)
C_SKIN_BASE  = (0xfb, 0xbc, 0x8d, 255)
C_SKIN_SHAD  = (0xdd, 0x8b, 0x66, 255)
C_SKIN_DEEP  = (0xcf, 0x76, 0x55, 255)
C_DARK_BRN   = (0x2b, 0x20, 0x16, 255)

def is_skin_color(arr: np.ndarray) -> np.ndarray:
    r, g, b, a = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
    return (a > 0) & (r >= 195) & (g >= 110) & (b >= 75) & (r > g + 25)

white_px = np.where((orig[..., 3] > 0) & (orig[..., 0] > 240) & (orig[..., 1] > 240) & (orig[..., 2] > 240))
print("Side sclera pixels in orig (x, y):", list(zip(white_px[1].tolist(), white_px[0].tolist())))

# 1. HELMET
helmet = keep_largest_cc(m_helmet)
helmet = pin_orig(helmet)
helmet_orig = (yy <= 15) & (xx >= 11) & (xx <= 35) & (orig[..., 3] > 0) & (~is_skin_color(orig))
helmet[helmet_orig] = orig[helmet_orig]
brim_back = (yy >= 14) & (yy <= 18) & (xx >= 11) & (xx <= 16) & (orig[..., 3] > 0) & (~is_skin_color(orig))
helmet[brim_back] = orig[brim_back]

# 2. HEAD BASE + SIDE FACE RIG (Brow, Eye, Blink, Neutral/Shout Mouth)
head_base = keep_largest_cc(mask_rect(m_head, 12, 3, 35, 33))
eye_box = (yy >= 15) & (yy <= 16) & (xx >= 25) & (xx <= 29)
mouth_box = (yy >= 22) & (yy <= 23) & (xx >= 27) & (xx <= 30)
face_excl = (helmet[..., 3] > 0) | eye_box | mouth_box
head_base = pin_orig(head_base, (~face_excl) & (yy >= 13) & (yy <= 32))
head_base[(head_base[..., 3] > 0) & (eye_box | mouth_box)] = C_SKIN_BASE

brow = np.zeros_like(orig)
brow[15, 25:29] = orig[15, 25:29]

eye_sclera = np.zeros_like(orig)
eye_pupil  = np.zeros_like(orig)
eye_closed = np.zeros_like(orig)
eye_sclera[16, 26:29] = C_WHITE
for x in range(26, 29):
    if orig[16, x, 0] < 120:
        eye_pupil[16, x] = orig[16, x]
eye_closed[15, 26:29] = C_SKIN_SHAD
eye_closed[16, 26:29] = C_BLACK

mouth_neutral = np.zeros_like(orig)
mouth_neutral[22:24, 27:31] = orig[22:24, 27:31]
mouth_neutral[np.all(mouth_neutral[..., :3] == C_SKIN_BASE[:3], axis=2)] = 0

mouth_shout = np.zeros_like(orig)
mouth_shout[22, 28:31] = C_SKIN_DEEP
mouth_shout[23, 29:31] = C_DARK_BRN

# 3. FIELD JACKET TORSO & PELVIS WAIST (from 07_JacketTorso above y=69, AI-inpainted behind near arm & gun!)
jacket_torso = keep_largest_cc(mask_rect(m_torso_nl, 6, 24, 38, 69))
arm_near_raw = mask_rect(m_arms, 0, 27, 32, 57)
arm_far_raw  = mask_rect(m_arms, 32, 43, 47, 57)
fg_mask = (
    (m_thompson[..., 3] > 0) |
    (arm_near_raw[..., 3] > 0) |
    (arm_far_raw[..., 3] > 0) |
    (head_base[..., 3] > 0)
)
jacket_torso = pin_orig(jacket_torso, (~fg_mask) & (xx >= 8) & (xx <= 35) & (yy >= 26) & (yy <= 69))

pelvis_waist = mask_rect(m_torso_nl, 8, 66, 35, 76)
pelvis_waist = pin_orig(pelvis_waist, (yy >= 68) & (yy <= 75) & (xx >= 10) & (xx <= 32))

# 4. M1A1 THOMPSON SMG (AI-inpainted behind hands & near elbow!)
thompson = keep_largest_cc(m_thompson)
# Keep Ming-Image's inpainted wood buttstock clean (don't let near olive elbow sleeve bleed onto the gun!)
thompson = mask_rect(thompson, 12, 42, W-1, 63)
thompson = pin_orig(thompson, (~is_skin_color(orig)) & (arm_near_raw[..., 3] == 0))

# 5. NEAR ARM (Viewer-left: Shoulder -> Elbow -> Forearm -> Trigger Hand)
arm_near_full = keep_largest_cc(arm_near_raw)
arm_near_full = pin_orig(arm_near_full, ~((thompson[..., 3] > 0) & (~is_skin_color(orig))))

arm_l_upper = mask_rect(arm_near_full, 0, 27, 22, 50)
arm_l_upper = add_circle_cap(arm_l_upper, 7.5, 48.0, 3.2, C_OLIVE_MID)

arm_l_fore = mask_rect(arm_near_full, 0, 44, 19, 56)
arm_l_fore[is_skin_color(arm_l_fore)] = 0
arm_l_fore = add_circle_cap(arm_l_fore, 7.5, 48.0, 3.0, C_OLIVE_MID)
arm_l_fore = add_circle_cap(arm_l_fore, 18.5, 51.0, 2.0, C_OLIVE_DARK)

hand_l = mask_rect(arm_near_full, 18, 47, 32, 57)
hand_l_skin = (xx >= 18) & (xx <= 31) & (yy >= 48) & (yy <= 56) & is_skin_color(orig)
hand_l[hand_l_skin] = orig[hand_l_skin]
hand_l_out = ndimage.binary_dilation(hand_l_skin) & (orig[..., 3] > 0) & (
    np.all(orig[..., :3] == C_BLACK[:3], axis=2) | np.all(orig[..., :3] == C_DARK_BRN[:3], axis=2)
) & (xx >= 18) & (xx <= 32) & (yy >= 47) & (yy <= 57)
hand_l[hand_l_out] = orig[hand_l_out]
hand_l = add_circle_cap(hand_l, 19.0, 51.0, 1.5, C_SKIN_BASE)

# 6. FAR ARM (Forward sleeve cuff + Foregrip hand)
arm_r_full = keep_largest_cc(arm_far_raw)
arm_r_fore = mask_rect(arm_r_full, 31, 45, 38, 56)
arm_r_fore[is_skin_color(arm_r_fore)] = 0
arm_r_fore = pin_orig(arm_r_fore, ~is_skin_color(orig))
arm_r_fore = add_circle_cap(arm_r_fore, 33.5, 51.0, 2.5, C_OLIVE_DARK)

hand_r = np.zeros_like(orig)
hand_r_skin = (xx >= 35) & (xx <= 46) & (yy >= 48) & (yy <= 56) & is_skin_color(orig)
hand_r[hand_r_skin] = orig[hand_r_skin]
hand_r_out = ndimage.binary_dilation(hand_r_skin) & (orig[..., 3] > 0) & (
    np.all(orig[..., :3] == C_BLACK[:3], axis=2) | np.all(orig[..., :3] == C_DARK_BRN[:3], axis=2)
) & (xx >= 35) & (xx <= 46) & (yy >= 48) & (yy <= 56)
hand_r[hand_r_out] = orig[hand_r_out]

# 7. NEAR LEG (from 07_JacketTorso below y=68) & FAR LEG (from 08_TrousersBoots)
leg_near_full = keep_largest_cc(mask_rect(m_torso_nl, 4, 68, 30, H-1))
leg_near_full = pin_orig(leg_near_full, (xx <= 26) & (yy >= 68))

leg_far_full = keep_largest_cc(m_leg_far)
leg_far_full = pin_orig(leg_far_full, (xx >= 21) & (yy >= 68))

thigh_l = mask_rect(leg_near_full, 0, 68, W-1, 88)
thigh_l = add_circle_cap(thigh_l, 18.0, 72.5, 4.5, C_OLIVE_MID)
thigh_l = add_circle_cap(thigh_l, 17.0, 87.0, 3.5, C_OLIVE_MID)

shin_l = mask_rect(leg_near_full, 0, 86, W-1, 101)
shin_l = add_circle_cap(shin_l, 17.0, 87.0, 3.2, C_OLIVE_MID)
shin_l = add_circle_cap(shin_l, 15.0, 100.5, 2.4, C_OLIVE_DARK)

boot_l = mask_rect(leg_near_full, 0, 99, W-1, H-1)
boot_l = add_circle_cap(boot_l, 15.0, 100.5, 2.2, C_BOOT_DARK)

thigh_r = mask_rect(leg_far_full, 0, 68, W-1, 88)
thigh_r = add_circle_cap(thigh_r, 26.5, 72.5, 4.2, C_OLIVE_DARK)
thigh_r = add_circle_cap(thigh_r, 27.0, 87.0, 3.2, C_OLIVE_MID)

shin_r = mask_rect(leg_far_full, 0, 86, W-1, 101)
shin_r = add_circle_cap(shin_r, 27.0, 87.0, 3.0, C_OLIVE_MID)
shin_r = add_circle_cap(shin_r, 26.0, 100.5, 2.4, C_OLIVE_DARK)

boot_r = mask_rect(leg_far_full, 0, 99, W-1, H-1)
boot_r = add_circle_cap(boot_r, 26.0, 100.5, 2.2, C_BOOT_DARK)

parts_dict = {
    "ArmR_Forearm":  arm_r_fore,
    "Thigh_R":       thigh_r,
    "Shin_R":        shin_r,
    "Boot_R":        boot_r,
    "Thigh_L":       thigh_l,
    "Shin_L":        shin_l,
    "Boot_L":        boot_l,
    "Pelvis_Waist":  pelvis_waist,
    "Jacket_Torso":  jacket_torso,
    "Head_Base":     head_base,
    "Brow":          brow,
    "Eye_Sclera":    eye_sclera,
    "Eye_Pupil":     eye_pupil,
    "Eye_Closed":    eye_closed,
    "Mouth_Neutral": mouth_neutral,
    "Mouth_Shout":   mouth_shout,
    "Helmet":        helmet,
    "Thompson_SMG":  thompson,
    "Hand_R":        hand_r,
    "ArmL_Upper":    arm_l_upper,
    "ArmL_Forearm":  arm_l_fore,
    "Hand_L":        hand_l,
}

DRAW_ORDER_NEUTRAL = [
    "ArmR_Forearm",
    "Thigh_R", "Shin_R", "Boot_R",
    "Thigh_L", "Shin_L", "Boot_L",
    "Pelvis_Waist", "Jacket_Torso",
    "Head_Base", "Brow", "Eye_Sclera", "Eye_Pupil", "Mouth_Neutral", "Helmet",
    "Thompson_SMG", "Hand_R",
    "ArmL_Upper", "ArmL_Forearm", "Hand_L",
]

manifest = {
    "width": W,
    "height": H,
    "reference_height": 114,
    "view_mode": "side",
    "facing": "right",
    "source": "Ming-Image-0.2-Design-Layer [CK-INT8 + Ultra Fast TaylorSeer] (pixel-snapped 56x118 1:1 grid, shared 19 colors)",
    "pivots": {
        "Pelvis":       [21.5,  70.0],
        "Torso":        [21.5,  62.0],
        "Head":         [23.5,  29.0],
        "Helmet":       [23.0,  11.0],
        "Shoulder_L":   [17.5,  35.0],
        "Elbow_L":      [ 7.5,  48.0],
        "Wrist_L":      [19.0,  51.0],
        "Shoulder_R":   [30.0,  38.0],
        "Wrist_R":      [36.0,  51.5],
        "Weapon_Grip":  [25.0,  50.0],
        "Hip_L":        [18.0,  72.5],
        "Knee_L":       [17.0,  87.0],
        "Ankle_L":      [15.0, 100.5],
        "Hip_R":        [26.5,  72.5],
        "Knee_R":       [27.0,  87.0],
        "Ankle_R":      [26.0, 100.5],
    },
    "draw_order": DRAW_ORDER_NEUTRAL,
    "parts": {}
}

for name, arr in parts_dict.items():
    fp = PARTS / f"{name}.png"
    Image.fromarray(arr, "RGBA").save(fp)
    op = arr[..., 3] > 0
    cnt = int(op.sum())
    if cnt > 0:
        ys_p, xs_p = np.where(op)
        bbox = [int(xs_p.min()), int(ys_p.min()), int(xs_p.max()), int(ys_p.max())]
    else:
        bbox = [0, 0, 0, 0]
    manifest["parts"][name] = {"file": f"{name}.png", "pixels": cnt, "bbox": bbox}
    print(f"  Part {name:16s}: {cnt:4d} px, bbox={bbox}")

(LAB / "rig_manifest.json").write_text(json.dumps(manifest, indent=2))

restack = Image.new("RGBA", (W, H), (0, 0, 0, 0))
for name in DRAW_ORDER_NEUTRAL:
    restack.alpha_composite(Image.fromarray(parts_dict[name], "RGBA"))
restack.save(LAB / "assets" / "restacked_neutral_1x.png")

rs_arr = np.array(restack)
orig_op = orig[..., 3] > 0
rs_op   = rs_arr[..., 3] > 0
exact = np.all(orig == rs_arr, axis=2) & orig_op
print(f"\nSide Neutral Restack Audit vs soldier_side_1x.png:")
print(f"  Orig opaque px : {int(orig_op.sum())}")
print(f"  Exact matches  : {int(exact.sum())} ({100.0*exact.sum()/orig_op.sum():.2f}%)")
print(f"  Missing px     : {int((orig_op & ~rs_op).sum())}")
print(f"  Extra px       : {int((rs_op & ~orig_op).sum())}")

def make_checker(w, h, cell=6):
    yy_c, xx_c = np.indices((h, w))
    g = ((xx_c // cell) + (yy_c // cell)) % 2
    return Image.fromarray(np.repeat(np.where(g[..., None] == 0, 230, 204).astype(np.uint8), 3, axis=2), mode="RGB")

tiles = [("ORIG 1x", orig), ("RESTACK F0", rs_arr)] + [(k, v) for k, v in parts_dict.items()]
sc = 2
tw, th = W * sc, H * sc
cols, pad, lh = 8, 6, 18
rows = (len(tiles) + cols - 1) // cols
sheet = Image.new("RGB", (cols * (tw + pad) + pad, rows * (th + lh + pad) + pad), (28, 30, 36))
draw = ImageDraw.Draw(sheet)
for i, (lbl, arr) in enumerate(tiles):
    r_i, c_i = divmod(i, cols)
    x, y = pad + c_i * (tw + pad), pad + r_i * (th + lh + pad)
    chk = make_checker(tw, th)
    up_i = Image.fromarray(arr, "RGBA").resize((tw, th), Image.NEAREST)
    chk.paste(up_i, (0, 0), up_i)
    sheet.paste(chk, (x, y))
    draw.text((x + 2, y + th + 2), lbl[:13], fill=(240, 240, 240))

sheet.save(LAB / "assets" / "parts_audit_sheet.png")
print("Saved Side parts_audit_sheet.png!")
