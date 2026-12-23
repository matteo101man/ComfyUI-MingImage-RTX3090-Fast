#!/usr/bin/env python3
"""
Build the complete 27-part pixel-exact articulated rig for the WWII American Soldier (M1 Thompson)
DIRECTLY from Ming-Image-0.2-Design-Layer [Ultra Fast TaylorSeer (~3.7x)] snapped RGBA layers:
  - Pinning visible top-layer colors to soldier_1x.png
  - Preserving Ming-Image's AI-inpainted field jacket behind the Thompson SMG & arms,
    face behind helmet/eyes/mouth, Thompson behind fingers, and separated combat legs!
  - Adding rounded joint caps at shoulders, elbows, wrists, hips, knees, and ankles
    so limbs articulate cleanly with zero cracks.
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

orig = np.array(Image.open(LAB / "assets" / "soldier_1x.png").convert("RGBA"))
H, W = orig.shape[:2]  # 118 x 53
yy, xx = np.indices((H, W))

def load_ming(name: str) -> np.ndarray:
    return np.array(Image.open(MING / f"ming_snapped_{name}.png").convert("RGBA"))

m_helmet   = load_ming("01_Helmet")
m_eyes     = load_ming("02_EyesBrows")
m_mouth    = load_ming("03_Mouth")
m_head     = load_ming("04_HeadBase")
m_thompson = load_ming("05_ThompsonSMG")
m_arms     = load_ming("06_ArmsHands")
m_torso    = load_ming("07_JacketTorso")
m_legs     = load_ming("08_TrousersBoots")
m_leg_l    = load_ming("Leg_ViewerLeft")
m_leg_r    = load_ming("Leg_ViewerRight")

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

# Exact palette constants from soldier_1x.png
C_BLACK      = (0x00, 0x00, 0x00, 255)
C_WHITE      = (0xff, 0xff, 0xff, 255)
C_OLIVE_DARK = (0x3e, 0x40, 0x2b, 255)
C_OLIVE_MID  = (0x6a, 0x67, 0x4b, 255)
C_OLIVE_HI   = (0x86, 0x83, 0x55, 255)
C_BOOT_DARK  = (0x53, 0x31, 0x22, 255)
C_BOOT_MID   = (0x8f, 0x52, 0x34, 255)
C_SKIN_BASE  = (0xfb, 0xbc, 0x8d, 255)
C_SKIN_SHAD  = (0xdd, 0x8b, 0x66, 255)
C_SKIN_DEEP  = (0xcf, 0x76, 0x55, 255)
C_DARK_BRN   = (0x2b, 0x20, 0x16, 255)

def is_skin_color(arr: np.ndarray) -> np.ndarray:
    # Matches peach skin ramp (#fbbc8d, #dd8b66, #cf7655)
    r, g, b, a = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
    return (a > 0) & (r >= 195) & (g >= 110) & (b >= 75) & (r > g + 25)

# Inspect eye/mouth pixels from orig so we stay 100% pixel-exact
white_px = np.where((orig[..., 3] > 0) & (orig[..., 0] > 240) & (orig[..., 1] > 240) & (orig[..., 2] > 240))
print("White sclera pixels in orig (x, y):", list(zip(white_px[1].tolist(), white_px[0].tolist())))

# =========================================================================
# 1. M1 STEEL HELMET (from Ming-Image 01_Helmet)
# =========================================================================
helmet = keep_largest_cc(m_helmet)
helmet = pin_orig(helmet)
# Also grab any olive/black helmet outline pixels at y<=15 that Ming left on head
helmet_orig = (yy <= 14) & (xx >= 13) & (xx <= 35) & (orig[..., 3] > 0) & (~is_skin_color(orig))
helmet[helmet_orig] = orig[helmet_orig]
# Plus ear-side brim on viewer-left (x=13..15, y=14..17)
brim_l = (yy >= 14) & (yy <= 17) & (xx >= 12) & (xx <= 16) & (orig[..., 3] > 0) & (~is_skin_color(orig))
helmet[brim_l] = orig[brim_l]

# =========================================================================
# 2. HEAD BASE + LIVE2D FACE RIG (Brows, Eyes, Blinks, Mouth)
# =========================================================================
head_base = keep_largest_cc(mask_rect(m_head, 12, 3, 36, 33))
eye_l_box = (yy >= 15) & (yy <= 16) & (xx >= 20) & (xx <= 24)
eye_r_box = (yy >= 15) & (yy <= 16) & (xx >= 28) & (xx <= 31)
mouth_box = (yy >= 22) & (yy <= 23) & (xx >= 23) & (xx <= 27)
face_excl = (helmet[..., 3] > 0) | eye_l_box | eye_r_box | mouth_box
head_base = pin_orig(head_base, (~face_excl) & (yy >= 13) & (yy <= 32))
# Clean skin fill behind eyes & mouth on head_base
head_base[(head_base[..., 3] > 0) & (eye_l_box | eye_r_box)] = C_SKIN_BASE
head_base[(head_base[..., 3] > 0) & mouth_box] = C_SKIN_BASE
# Keep eyes/brows clean & exact from orig
brow_l = np.zeros_like(orig)
brow_r = np.zeros_like(orig)
brow_l[15, 20:25] = orig[15, 20:25]
brow_r[15, 28:32] = orig[15, 28:32]

eye_sclera_l = np.zeros_like(orig)
eye_sclera_r = np.zeros_like(orig)
eye_pupil_l  = np.zeros_like(orig)
eye_pupil_r  = np.zeros_like(orig)
eye_closed_l = np.zeros_like(orig)
eye_closed_r = np.zeros_like(orig)

# Left eye (x=21..24, y=16): white sclera + dark pupil from orig
eye_sclera_l[16, 21:25] = C_WHITE
for x in range(21, 25):
    if orig[16, x, 0] < 120:
        eye_pupil_l[16, x] = orig[16, x]
eye_closed_l[15, 21:25] = C_SKIN_SHAD
eye_closed_l[16, 21:25] = C_BLACK

# Right eye (x=28..31, y=16)
eye_sclera_r[16, 28:31] = C_WHITE
for x in range(28, 31):
    if orig[16, x, 0] < 120:
        eye_pupil_r[16, x] = orig[16, x]
eye_closed_r[15, 28:31] = C_SKIN_SHAD
eye_closed_r[16, 28:31] = C_BLACK

mouth_neutral = np.zeros_like(orig)
mouth_neutral[22:24, 24:28] = orig[22:24, 24:28]
# Keep only non-skin-base pixels in mouth
m_is_base = np.all(mouth_neutral[..., :3] == C_SKIN_BASE[:3], axis=2)
mouth_neutral[m_is_base] = 0

mouth_shout = np.zeros_like(orig)
mouth_shout[22, 24:28] = C_SKIN_DEEP
mouth_shout[23, 25:27] = C_DARK_BRN

# =========================================================================
# 3. FIELD JACKET TORSO & WEBBING + PELVIS WAIST (AI-inpainted behind gun!)
# =========================================================================
jacket_torso = keep_largest_cc(m_torso)
# Exclude Thompson & arms when pinning orig so Ming's AI-inpainted jacket behind the gun stays intact!
arm_l_raw = mask_rect(m_arms, 0, 29, 18, 56)
arm_l_fore_from_head = mask_rect(m_head, 2, 42, 29, 58)
arm_r_raw = mask_rect(m_arms, 32, 29, W-1, 61)
fg_arms_gun = (
    (m_thompson[..., 3] > 0) |
    (arm_l_raw[..., 3] > 0) |
    (arm_l_fore_from_head[..., 3] > 0) |
    (arm_r_raw[..., 3] > 0) |
    (head_base[..., 3] > 0)
)
jacket_torso = pin_orig(jacket_torso, (~fg_arms_gun) & (xx >= 11) & (xx <= 38) & (yy >= 27) & (yy <= 70))

# Pelvis / waist bridge (y=66..76 from 08_TrousersBoots so hips never crack!)
pelvis_waist = mask_rect(m_legs, 0, 66, W-1, 76)
pelvis_waist = pin_orig(pelvis_waist, (yy >= 68) & (yy <= 75) & (xx >= 12) & (xx <= 37))

# =========================================================================
# 4. M1A1 THOMPSON SUBMACHINE GUN (from Ming-Image 05_ThompsonSMG!)
# =========================================================================
thompson = keep_largest_cc(m_thompson)
# Trim the tiny 2px suspender sliver above the receiver (x=27..31, y<=43)
thompson[(yy <= 43) & (xx >= 27) & (xx <= 31)] = 0
# Remove skin fingers from Thompson layer where Hand_R wraps beneath the foregrip
thompson[(yy >= 54) & (xx >= 33) & (xx <= 42) & is_skin_color(thompson)] = 0
# Pin visible gun pixels from orig EXCEPT peach skin hand pixels overlapping the stock/foregrip!
thompson = pin_orig(thompson, ~is_skin_color(orig))

# =========================================================================
# 5. VIEWER-LEFT ARM (NEAR ARM: Shoulder -> Elbow -> Forearm -> Trigger Hand)
# =========================================================================
# Combine upper sleeve from 06_ArmsHands + forearm/hand from 04_HeadBase CC2!
arm_l_upper = keep_largest_cc(arm_l_raw)
arm_l_upper = pin_orig(arm_l_upper, ~((thompson[..., 3] > 0) & (xx >= 10) & (yy >= 40) & (yy <= 46)))
arm_l_upper = mask_rect(arm_l_upper, 0, 29, 17, 50)
arm_l_upper = add_circle_cap(arm_l_upper, 9.0, 48.5, 3.0, C_OLIVE_MID)

arm_l_fore_full = keep_largest_cc(arm_l_fore_from_head)
# Also capture any olive forearm pixels from orig between x=4..17, y=46..55
arm_l_fore_orig = (xx >= 3) & (xx <= 18) & (yy >= 46) & (yy <= 55) & (orig[..., 3] > 0) & (~is_skin_color(orig)) & (thompson[..., 3] == 0)
arm_l_fore_full[arm_l_fore_orig] = orig[arm_l_fore_orig]
arm_l_fore_full = pin_orig(arm_l_fore_full)

arm_l_fore = mask_rect(arm_l_fore_full, 0, 44, 17, 57)
arm_l_fore[is_skin_color(arm_l_fore)] = 0
arm_l_fore = add_circle_cap(arm_l_fore, 9.0, 48.5, 2.8, C_OLIVE_MID)
arm_l_fore = add_circle_cap(arm_l_fore, 16.5, 51.0, 2.0, C_OLIVE_DARK)

hand_l = mask_rect(arm_l_fore_full, 16, 46, 28, 57)
# Ensure exact skin hand + dark outline pixels around trigger hand (x=16..27, y=47..56)
hand_l_skin = (xx >= 16) & (xx <= 27) & (yy >= 47) & (yy <= 56) & is_skin_color(orig)
hand_l[hand_l_skin] = orig[hand_l_skin]
hand_l_out = ndimage.binary_dilation(hand_l_skin) & (orig[..., 3] > 0) & (
    np.all(orig[..., :3] == C_BLACK[:3], axis=2) | np.all(orig[..., :3] == C_DARK_BRN[:3], axis=2)
) & (xx >= 16) & (xx <= 27) & (yy >= 47) & (yy <= 57)
hand_l[hand_l_out] = orig[hand_l_out]
hand_l = add_circle_cap(hand_l, 17.5, 51.0, 1.5, C_SKIN_BASE)

# =========================================================================
# 6. VIEWER-RIGHT ARM (FAR ARM: Shoulder -> Elbow -> Forearm -> Foregrip Hand)
# =========================================================================
arm_r_full = keep_largest_cc(arm_r_raw)
arm_r_full = pin_orig(arm_r_full, ~(thompson[..., 3] > 0))

arm_r_upper = mask_rect(arm_r_full, 32, 29, W-1, 49)
arm_r_upper = add_circle_cap(arm_r_upper, 40.5, 47.5, 2.8, C_OLIVE_MID)

arm_r_fore = mask_rect(arm_r_full, 33, 46, W-1, 55)
arm_r_fore = add_circle_cap(arm_r_fore, 40.5, 47.5, 2.6, C_OLIVE_MID)

# Foregrip hand (skin fingers wrapping under wooden foregrip at x=33..41, y=52..59)
hand_r = np.zeros_like(orig)
hand_r_skin = (xx >= 33) & (xx <= 42) & (yy >= 51) & (yy <= 59) & is_skin_color(orig)
hand_r[hand_r_skin] = orig[hand_r_skin]
hand_r_out = ndimage.binary_dilation(hand_r_skin) & (orig[..., 3] > 0) & (
    np.all(orig[..., :3] == C_BLACK[:3], axis=2) | np.all(orig[..., :3] == C_DARK_BRN[:3], axis=2)
) & (xx >= 32) & (xx <= 42) & (yy >= 51) & (yy <= 59)
hand_r[hand_r_out] = orig[hand_r_out]

# =========================================================================
# 7. BOTH COMBAT LEGS + BROWN LACE-UP BOOTS (Stage 2 Left & Right Legs!)
# =========================================================================
leg_l_full = keep_largest_cc(m_leg_l)
leg_l_full = pin_orig(leg_l_full, (xx <= 26) & (yy >= 68))
leg_r_full = keep_largest_cc(m_leg_r)
leg_r_full = pin_orig(leg_r_full, (xx >= 24) & (yy >= 68))

# Split cleanly at knee (y=86) and ankle/boot top (y=100) with rounded joint caps!
thigh_l = mask_rect(leg_l_full, 0, 67, W-1, 87)
thigh_l = add_circle_cap(thigh_l, 19.0, 72.0, 4.2, C_OLIVE_MID)
thigh_l = add_circle_cap(thigh_l, 19.5, 86.5, 3.2, C_OLIVE_MID)

shin_l = mask_rect(leg_l_full, 0, 85, W-1, 101)
shin_l = add_circle_cap(shin_l, 19.5, 86.5, 3.0, C_OLIVE_MID)
shin_l = add_circle_cap(shin_l, 19.0, 100.5, 2.4, C_OLIVE_DARK)

boot_l = mask_rect(leg_l_full, 0, 99, W-1, H-1)
boot_l = add_circle_cap(boot_l, 19.0, 100.5, 2.2, C_BOOT_DARK)

thigh_r = mask_rect(leg_r_full, 0, 67, W-1, 87)
thigh_r = add_circle_cap(thigh_r, 30.5, 72.0, 4.2, C_OLIVE_MID)
thigh_r = add_circle_cap(thigh_r, 32.0, 86.5, 3.2, C_OLIVE_MID)

shin_r = mask_rect(leg_r_full, 0, 85, W-1, 101)
shin_r = add_circle_cap(shin_r, 32.0, 86.5, 3.0, C_OLIVE_MID)
shin_r = add_circle_cap(shin_r, 33.0, 100.5, 2.4, C_OLIVE_DARK)

boot_r = mask_rect(leg_r_full, 0, 99, W-1, H-1)
boot_r = add_circle_cap(boot_r, 33.0, 100.5, 2.2, C_BOOT_DARK)

parts_dict = {
    "ArmR_Upper":    arm_r_upper,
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
    "Brow_L":        brow_l,
    "Brow_R":        brow_r,
    "Eye_Sclera_L":  eye_sclera_l,
    "Eye_Pupil_L":   eye_pupil_l,
    "Eye_Closed_L":  eye_closed_l,
    "Eye_Sclera_R":  eye_sclera_r,
    "Eye_Pupil_R":   eye_pupil_r,
    "Eye_Closed_R":  eye_closed_r,
    "Mouth_Neutral": mouth_neutral,
    "Mouth_Shout":   mouth_shout,
    "Helmet":        helmet,
    "ArmL_Upper":    arm_l_upper,
    "ArmL_Forearm":  arm_l_fore,
    "Thompson_SMG":  thompson,
    "Hand_R":        hand_r,
    "Hand_L":        hand_l,
}

DRAW_ORDER_NEUTRAL = [
    "ArmR_Upper", "ArmR_Forearm",
    "Thigh_R", "Shin_R", "Boot_R",
    "Thigh_L", "Shin_L", "Boot_L",
    "Pelvis_Waist", "Jacket_Torso",
    "Head_Base", "Brow_L", "Brow_R",
    "Eye_Sclera_L", "Eye_Pupil_L", "Eye_Sclera_R", "Eye_Pupil_R",
    "Mouth_Neutral",
    "Helmet",
    "ArmL_Upper", "ArmL_Forearm",
    "Thompson_SMG",
    "Hand_R", "Hand_L",
]

manifest = {
    "width": W,
    "height": H,
    "reference_height": 114,
    "facing": "right",
    "source": "Ming-Image-0.2-Design-Layer [Ultra Fast TaylorSeer (~3.7x)] (pixel-snapped 53x118 1:1 grid, 19 exact colors)",
    "pivots": {
        "Pelvis":       [24.5,  70.0],
        "Torso":        [24.5,  62.0],
        "Head":         [24.5,  29.0],
        "Helmet":       [24.0,  11.0],
        "Shoulder_L":   [13.5,  35.5],
        "Elbow_L":      [ 9.0,  48.5],
        "Wrist_L":      [17.5,  51.0],
        "Shoulder_R":   [36.5,  35.5],
        "Elbow_R":      [40.5,  47.5],
        "Wrist_R":      [38.0,  54.0],
        "Weapon_Grip":  [23.0,  51.0],
        "Hip_L":        [19.0,  72.0],
        "Knee_L":       [19.5,  86.5],
        "Ankle_L":      [19.0, 100.5],
        "Hip_R":        [30.5,  72.0],
        "Knee_R":       [32.0,  86.5],
        "Ankle_R":      [33.0, 100.5],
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
print(f"\nNeutral Restack Audit vs soldier_1x.png:")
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
print("Saved parts_audit_sheet.png!")
