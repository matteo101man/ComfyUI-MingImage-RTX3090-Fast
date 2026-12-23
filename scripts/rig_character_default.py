#!/usr/bin/env python3
"""
Default Independent-Limb Cutout Rigging Pipeline for Ming-Image-0.2-Design-Layer.

Runs a 2-stage hierarchical decomposition on your local ComfyUI server (RTX 3090):
  Stage 1: Full character -> Front Hair, Eyes/Brows, Nose, Mouth, Head Base,
           Torso/Topwear, Arms & Hands, Bottomwear, Legs & Footwear, Back Hair, Background
  Stage 2:
    - Arms & Hands -> AI wrist separation (Hands) + circular elbow-cap split (UpperArm / Forearm)
    - Bottomwear   -> AI left/right pant leg split + automatic Pelvis Bridge layer
    - Disconnected L/R pairs (Eyes/Brows, Lower Legs & Shoes, Back Hair) -> lossless _R / _L split
  Stage 3:
    - Saves all individual transparent RGBA PNGs, restack verification, preview sheet,
      and a lossless-verified multi-layer .psd for Live2D / Spine / Photoshop / Moho / Unity 2D.

Naming convention (standard 2D rigging):
  _R = character's right (viewer's left)
  _L = character's left  (viewer's right)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

COMFY_ROOT = Path(os.environ.get("COMFY_ROOT", str(Path(__file__).resolve().parent.parent)))
VENV_PYTHON = Path(sys.executable)
PSD_SCRIPT = COMFY_ROOT / "scripts" / "layers_to_psd.py"
COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")

DIT_MODEL = "ming_image_0.2_design_layer_yebisu_int8_bf16mix.safetensors"
TE_MODEL = "ming_image_0.2_ling_mini_2.0_layer_yebisu_w4a8_mix.safetensors"
VAE_MODEL = "ming_image_vae_bf16.safetensors"

SPEED_PRESET_MAP = {
    "exact": "Exact (Lossless)",
    "balanced": "Balanced Fast (~1.5x)",
    "turbo": "Turbo Fast (~2x)",
    "ultra": "Ultra Fast TaylorSeer (~3.7x)",
}
ACTIVE_SPEED_MODE = os.environ.get("MING_SPEED_MODE", "exact").strip().lower()
if ACTIVE_SPEED_MODE not in SPEED_PRESET_MAP:
    ACTIVE_SPEED_MODE = "exact"

DEFAULT_STAGE1_PROMPT = """Decompose this image into 11 layers with the following specifications:

Number of layers: 11
Layer 1: Front Hair. Front bangs, crown hair, and cheek-framing side hair locks covering the forehead and upper face.
Layer 2: Eyes and Eyebrows. Both eyes (irises, pupils, sclera, lashes, outlines) and both eyebrows above the eyes.
Layer 3: Nose. Visible drawn nose shape or nose line centered on the face.
Layer 4: Mouth. Visible drawn lips or mouth centered on the lower face.
Layer 5: Head (Source Base). Underlying skin base forming the face, chin, and visible ears with crisp outlines, excluding facial features and hair.
Layer 6: Topwear. Torso clothing, upper outfit, collar, and neck/chest skin base forming the central torso unit.
Layer 7: Arms and Hands. Both outstretched arms, sleeves (if any), and open hands extending outward to the viewer's left and right sides.
Layer 8: Bottomwear. Pants, trousers, shorts, or skirt covering the hips, waist, and upper legs.
Layer 9: Legs and Footwear (Both). Both unoccluded lower legs, ankles, socks, and shoes standing apart without overlap.
Layer 10: Back Hair. Hair behind the head, twin buns, ponytails, ribbons, or long rear hair flowing behind the ears and arms.
Layer 11: Background. Plain solid backdrop behind the character."""

STAGE2_ARMS_PROMPT = """Decompose this image into 4 layers with the following specifications:

Number of layers: 4
Layer 1: Hands. Both open hands extending outward past the wrists on the viewer's far left and far right, with clean rounded wrist joints and crisp outlines.
Layer 2: Forearms. Both forearms spanning from the elbows to the wrists on the viewer's left and right sides, with clean rounded elbow and wrist ends.
Layer 3: Upper Arms. Both upper arms and shoulders spanning from the inner torso side to the elbows on the viewer's left and right sides, with clean rounded ends.
Layer 4: Background. Plain, solid pure white backdrop."""

STAGE2_PANTS_PROMPT = """Decompose this image into 3 layers with the following specifications:

Number of layers: 3
Layer 1: Pant Leg (Viewer Left). The upper leg garment / pant leg on the viewer's left side, including its upper hip and thigh cleanly completed with outlines.
Layer 2: Pant Leg (Viewer Right). The upper leg garment / pant leg on the viewer's right side, including its upper hip and thigh cleanly completed with outlines.
Layer 3: Background. Plain, solid pure white backdrop."""

STAGE2_BACKHAIR_PROMPT = """Decompose this image into 3 layers with the following specifications:

Number of layers: 3
Layer 1: Hair Buns or Upper Back Hair. Upper back hair mass or twin hair buns at the top with crisp outlines, without hanging ribbons or tails.
Layer 2: Hair Ribbons or Flowing Tails. Long hanging ribbons, braids, or flowing lower hair tails on both sides with crisp outlines.
Layer 3: Background. Plain, solid pure white backdrop."""


def round16(val: float) -> int:
    return max(64, int(round(val / 16.0)) * 16)


def compute_working_size(src_w: int, src_h: int, target_size: int) -> tuple[int, int]:
    """Aspect-preserving multiples of 16 matching target_size^2 pixel budget."""
    area = float(target_size * target_size)
    aspect = src_w / float(src_h)
    w = round16(math.sqrt(area * aspect))
    h = round16(math.sqrt(area / aspect))
    return w, h


def is_comfy_alive() -> bool:
    try:
        with urllib.request.urlopen(f"{COMFY_URL}/system_stats", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def ensure_comfy_server() -> subprocess.Popen | None:
    if is_comfy_alive():
        print("[Rig] Connected to running ComfyUI server at", COMFY_URL, flush=True)
        return None
    print("[Rig] ComfyUI not running — starting temporary server on", COMFY_URL, "...", flush=True)
    env = os.environ.copy()
    env["HF_HOME"] = str(COMFY_ROOT / ".cache" / "huggingface")
    env["TORCH_HOME"] = str(COMFY_ROOT / ".cache" / "torch")
    tmp = COMFY_ROOT / ".cache" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env["TMP"] = str(tmp)
    env["TEMP"] = str(tmp)
    proc = subprocess.Popen(
        [str(VENV_PYTHON), "main.py", "--listen", "127.0.0.1", "--port", "8188"],
        cwd=str(COMFY_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(90):
        if is_comfy_alive():
            print("[Rig] Temporary ComfyUI server ready!", flush=True)
            return proc
        if proc.poll() is not None:
            raise RuntimeError(f"ComfyUI exited early with code {proc.returncode}")
        time.sleep(1)
    proc.terminate()
    raise RuntimeError("Timed out waiting for ComfyUI server to start.")


def run_comfy_decompose(
    input_filename: str,
    prompt_text: str,
    n_layers: int,
    width: int,
    height: int,
    prefix: str,
    seed: int = 42,
    steps: int = 12,
    cfg: float = 2.0,
    speed_mode: str | None = None,
) -> list[Path]:
    mode = (speed_mode or ACTIVE_SPEED_MODE).strip().lower()
    if mode not in SPEED_PRESET_MAP:
        raise ValueError(f"Unsupported speed mode {mode!r}; use one of {list(SPEED_PRESET_MAP)}")
    preset_label = SPEED_PRESET_MAP[mode]

    model_ref = ["6", 0]
    workflow = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": DIT_MODEL, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": TE_MODEL, "type": "lumina2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_MODEL}},
        "4": {"class_type": "LoadImage", "inputs": {"image": input_filename}},
        "5": {"class_type": "ImageScale", "inputs": {"image": ["4", 0], "upscale_method": "lanczos", "width": width, "height": height, "crop": "disabled"}},
        "6": {"class_type": "ModelSamplingFlux", "inputs": {"model": ["1", 0], "max_shift": 1.15, "base_shift": 0.5, "width": width, "height": height}},
        "7": {"class_type": "TextEncodeMingImageEdit", "inputs": {"clip": ["2", 0], "images.image_1": ["5", 0], "vae": ["3", 0], "prompt": prompt_text}},
        "8": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["7", 0]}},
        "9": {"class_type": "EmptyQwenImageLayeredLatentImage", "inputs": {"width": width, "height": height, "layers": n_layers, "batch_size": 1}},
        "10": {"class_type": "KSampler", "inputs": {"model": model_ref, "positive": ["7", 0], "negative": ["8", 0], "latent_image": ["9", 0], "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "11": {"class_type": "LatentCutToBatch", "inputs": {"samples": ["10", 0], "dim": "t", "slice_size": 1}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": prefix}},
    }
    if mode != "exact":
        workflow["6b"] = {
            "class_type": "MingImageSpeedPreset",
            "inputs": {"model": ["6", 0], "preset": preset_label},
        }
        workflow["10"]["inputs"]["model"] = ["6b", 0]
    t0 = time.time()
    req = urllib.request.Request(
        f"{COMFY_URL}/prompt",
        data=json.dumps({"prompt": workflow}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        pid = json.loads(r.read())["prompt_id"]
    print(f"[Rig] Queued {prefix} ({width}x{height}, {n_layers} layers, speed={preset_label})...", flush=True)

    while True:
        time.sleep(0.25)
        with urllib.request.urlopen(f"{COMFY_URL}/history/{pid}", timeout=5) as r:
            hist = json.loads(r.read())
        if pid in hist:
            elapsed = time.time() - t0
            status = hist[pid].get("status", {})
            if status.get("status_str") != "success":
                raise RuntimeError(f"ComfyUI job {prefix} failed: {status}")
            files = [COMFY_ROOT / "output" / im["filename"] for im in hist[pid]["outputs"]["13"]["images"]]
            print(f"[Rig] Finished {prefix} in {elapsed:.1f}s ({len(files)} frames)", flush=True)
            return files


def opaque_count(im: Image.Image, thresh: int = 20) -> int:
    arr = np.array(im.convert("RGBA"))
    return int((arr[..., 3] > thresh).sum())


def composite_on_white(im: Image.Image, save_path: Path) -> None:
    rgba = im.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    bg.alpha_composite(rgba)
    bg.convert("RGB").save(save_path)


def has_disconnected_lr_pair(im: Image.Image, min_area: int = 40) -> tuple[bool, int]:
    """Check if image splits cleanly into two left/right islands across a center x."""
    arr = np.array(im.convert("RGBA"))
    mask = arr[..., 3] > 20
    if mask.sum() < min_area * 2:
        return False, im.width // 2
    lbl, n = ndimage.label(mask)
    comps = []
    for i in range(1, n + 1):
        ys, xs = np.where(lbl == i)
        if len(xs) >= min_area:
            comps.append((len(xs), int(xs.min()), int(xs.max()), float(xs.mean())))
    if len(comps) < 2:
        return False, im.width // 2
    comps.sort(key=lambda c: -c[0])
    c1, c2 = comps[0], comps[1]
    left_c, right_c = (c1, c2) if c1[3] < c2[3] else (c2, c1)
    if left_c[2] < right_c[1]:
        mid_x = (left_c[2] + right_c[1]) // 2
        return True, mid_x
    return False, im.width // 2


def split_lr_img(im: Image.Image, mid_x: int) -> tuple[Image.Image, Image.Image]:
    """Return (character_R [viewer left], character_L [viewer right])."""
    arr = np.array(im.convert("RGBA"))
    left_v = arr.copy()
    left_v[:, mid_x:, :] = 0
    right_v = arr.copy()
    right_v[:, :mid_x, :] = 0
    return Image.fromarray(left_v, "RGBA"), Image.fromarray(right_v, "RGBA")


def split_arm_at_elbow(arm_no_hand_im: Image.Image, hand_im: Image.Image, side: str) -> tuple[Image.Image, Image.Image]:
    """
    Universal vector-aligned elbow splitter (works on T-pose, A-pose, and 3/4 angled arms!).
    Finds shoulder & wrist in 2D, places elbow at 48% along Shoulder->Wrist, and creates
    a circular joint-cap overlap centered on the elbow pivot.
    """
    W, H = arm_no_hand_im.size
    arm_arr = np.array(arm_no_hand_im.convert("RGBA"))
    hand_arr = np.array(hand_im.convert("RGBA"))
    arm_mask = arm_arr[..., 3] > 20
    hand_mask = hand_arr[..., 3] > 20
    if not arm_mask.any():
        blank = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        return blank, blank

    ay, ax = np.where(arm_mask)
    x_span = float(ax.max() - ax.min())
    y_span = float(ay.max() - ay.min())

    # Estimate wrist from hand pixels closest to arm, or outer tip of arm
    if hand_mask.any():
        hy, hx = np.where(hand_mask)
        if x_span >= y_span * 1.4:
            # Mostly horizontal T-pose arm
            sel = hx >= np.percentile(hx, 80) if side == "R" else hx <= np.percentile(hx, 20)
        else:
            # Angled A-pose arm (hand at lower end)
            sel = hy <= np.percentile(hy, 20)
        wr = np.array([float(hx[sel].mean()), float(hy[sel].mean())])
    else:
        wr = np.array([float(ax.min() if side == "R" else ax.max()), float(ay.mean())])

    # Estimate shoulder from inner/upper end of arm shaft
    if x_span >= y_span * 1.4:
        ssel = ax >= np.percentile(ax, 90) if side == "R" else ax <= np.percentile(ax, 10)
    else:
        ssel = ay <= np.percentile(ay, 10)
    sh = np.array([float(ax[ssel].mean()), float(ay[ssel].mean())])

    vec = wr - sh
    length = float(np.linalg.norm(vec))
    u = vec / max(1.0, length)
    n_perp = np.array([-u[1], u[0]])
    elbow = sh + 0.48 * vec

    pts = np.stack([ax, ay], axis=1) - elbow
    proj_along = pts @ u
    proj_perp = pts @ n_perp
    near_elbow = np.abs(proj_along) <= 8.0
    if near_elbow.any():
        half_thick = max(8.0, float((proj_perp[near_elbow].max() - proj_perp[near_elbow].min()) * 0.54))
        elbow = elbow + n_perp * float(proj_perp[near_elbow].mean())
    else:
        half_thick = 13.0

    yy, xx = np.indices((H, W), dtype=np.float32)
    dx = xx - elbow[0]
    dy = yy - elbow[1]
    s_along = dx * u[0] + dy * u[1]
    cap = np.hypot(dx, dy) <= half_thick

    upper = arm_arr.copy()
    upper[~((s_along <= 0.0) | cap)] = 0
    forearm = arm_arr.copy()
    forearm[~((s_along >= 0.0) | cap)] = 0
    return Image.fromarray(upper, "RGBA"), Image.fromarray(forearm, "RGBA")


def split_leg_at_knee(pant_im: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Split a pant leg into Thigh + Shin with a smooth circular knee-cap overlap (Analipsi standard)."""
    W, H = pant_im.size
    arr = np.array(pant_im.convert("RGBA"))
    mask = arr[..., 3] > 20
    if not mask.any():
        blank = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        return blank, blank
    ys, xs = np.where(mask)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    ky = y0 + 0.54 * (y1 - y0)
    band = mask[max(0, int(ky) - 8) : min(H, int(ky) + 9), :]
    bxs = np.where(band.any(axis=0))[0]
    if len(bxs):
        kx = float(bxs.mean())
        kr = max(16.0, float(bxs.max() - bxs.min()) * 0.46)
    else:
        kx = 0.5 * (x0 + x1)
        kr = max(16.0, (x1 - x0) * 0.42)

    yy, xx = np.indices((H, W), dtype=np.float32)
    cap = np.hypot(xx - kx, yy - ky) <= kr
    thigh = arr.copy()
    thigh[~((yy <= ky) | cap)] = 0
    shin = arr.copy()
    shin[~((yy >= ky) | cap)] = 0
    return Image.fromarray(thigh, "RGBA"), Image.fromarray(shin, "RGBA")


def split_foot_at_ankle(lowerleg_im: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Split a lower-leg+shoe layer into upper Calf/Ankle + Foot/Shoe at the narrowest ankle pinch."""
    W, H = lowerleg_im.size
    arr = np.array(lowerleg_im.convert("RGBA"))
    mask = arr[..., 3] > 20
    if not mask.any():
        blank = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        return blank, blank
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    leg_h = max(1, y1 - y0)

    # Search the ankle band (42%..78% down from top of lower-leg layer) for narrowest row width
    s0 = y0 + int(0.42 * leg_h)
    s1 = max(s0 + 2, y0 + int(0.78 * leg_h))
    best_y = y0 + int(0.66 * leg_h)
    best_w = 1e9
    for y in range(s0, min(H, s1)):
        row_xs = np.where(mask[y])[0]
        if len(row_xs) >= 3:
            rw = float(row_xs.max() - row_xs.min() + 1)
            if rw <= best_w:
                best_w = rw
                best_y = y

    ay = float(best_y)
    band = mask[max(0, best_y - 4) : min(H, best_y + 5), :]
    bxs = np.where(band.any(axis=0))[0]
    if len(bxs):
        ax = float(bxs.mean())
        ar = max(8.0, float(bxs.max() - bxs.min()) * 0.52)
    else:
        ax = float(xs.mean())
        ar = max(8.0, leg_h * 0.12)

    yy, xx = np.indices((H, W), dtype=np.float32)
    cap = np.hypot(xx - ax, yy - ay) <= ar
    calf = arr.copy()
    calf[~((yy <= ay) | cap)] = 0
    foot = arr.copy()
    foot[~((yy >= ay) | cap)] = 0
    return Image.fromarray(calf, "RGBA"), Image.fromarray(foot, "RGBA")


def build_pelvis_bridge(bottomwear_im: Image.Image) -> Image.Image:
    """Extract rounded Pelvis / Hip Bridge layer from the unified Bottomwear layer."""
    W, H = bottomwear_im.size
    arr = np.array(bottomwear_im.convert("RGBA"))
    mask = arr[..., 3] > 20
    if not mask.any():
        return Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ys, xs = np.where(mask)
    y_top, y_bot = int(ys.min()), int(ys.max())
    pant_h = max(1, y_bot - y_top)
    x_cx = int(round(xs.mean()))

    # Start crotch search well below the waistband (28%..72% of pant height)
    y_crotch = y_top + int(0.42 * pant_h)
    search_lo = y_top + int(0.28 * pant_h)
    search_hi = max(search_lo + 2, y_bot - int(0.18 * pant_h))
    for y in range(search_lo, min(H, search_hi)):
        left_ok = mask[y, max(0, x_cx - 48):max(0, x_cx - 6)].sum() >= 6
        right_ok = mask[y, min(W, x_cx + 6):min(W, x_cx + 48)].sum() >= 6
        center_gap = not mask[y, max(0, x_cx - 2):min(W, x_cx + 3)].any()
        if left_ok and right_ok and center_gap:
            y_crotch = y
            break

    band = mask[max(y_top, y_crotch - 14):min(H, y_crotch + 4)]
    hip_xs = np.where(band.any(axis=0))[0]
    hip_half_w = max(28.0, ((hip_xs.max() - hip_xs.min()) if len(hip_xs) else 80) * 0.50)
    y_pelvis_center = y_top + 0.55 * (y_crotch - y_top)
    ry = max(22.0, (y_crotch - y_pelvis_center) + 14.0)

    yy, xx = np.indices((H, W), dtype=np.float32)
    ellipse = (((xx - x_cx) / hip_half_w) ** 2 + ((yy - y_pelvis_center) / ry) ** 2) <= 1.0
    pelvis_region = (yy <= y_pelvis_center) | ellipse

    pelvis = arr.copy()
    pelvis[~pelvis_region] = 0
    return Image.fromarray(pelvis, "RGBA")


def ensure_split_pant_legs(
    bottomwear_im: Image.Image,
    pant_r: Image.Image,
    pant_l: Image.Image,
) -> tuple[Image.Image, Image.Image]:
    """Ensure left and right pant legs are both populated and cleanly separated at the crotch seam."""
    cnt_r = opaque_count(pant_r, thresh=20)
    cnt_l = opaque_count(pant_l, thresh=20)
    hi = max(cnt_r, cnt_l)
    lo = min(cnt_r, cnt_l)
    # If AI produced two balanced, distinct pant legs, verify they are ordered viewer-left (_R) / viewer-right (_L)
    if hi >= 100 and lo >= int(0.25 * hi):
        cx_r = layer_pivot(pant_r)[0]
        cx_l = layer_pivot(pant_l)[0]
        return (pant_r, pant_l) if cx_r <= cx_l else (pant_l, pant_r)

    # Fallback: split the crisp Stage-1 bottomwear cleanly along the lowest-density crotch column
    src_im = bottomwear_im if opaque_count(bottomwear_im, thresh=20) >= 100 else (pant_r if cnt_r >= cnt_l else pant_l)
    W, H = src_im.size
    arr = np.array(src_im.convert("RGBA"))
    mask = arr[..., 3] > 20
    if not mask.any():
        blank = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        return blank, blank

    ys, xs = np.where(mask)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    mid_x = 0.5 * (x0 + x1)
    y_lo = y0 + int(0.32 * (y1 - y0))
    x_lo = max(x0 + 4, int(mid_x - max(18, 0.22 * (x1 - x0))))
    x_hi = min(x1 - 4, int(mid_x + max(18, 0.22 * (x1 - x0))))
    if x_hi > x_lo:
        col_sum = mask[y_lo:y1, x_lo:x_hi].sum(axis=0)
        split_x = float(x_lo + int(np.argmin(col_sum)))
    else:
        split_x = float(mid_x)

    yy, xx = np.indices((H, W), dtype=np.float32)
    # Keep a tiny 2px overlap at the hip top only so pelvis+thighs never show a seam gap
    hip_top_y = y0 + 0.30 * (y1 - y0)
    r_arr = arr.copy()
    r_arr[(xx > split_x + 1.0) & ~((yy < hip_top_y) & (xx <= split_x + 4.0))] = 0
    l_arr = arr.copy()
    l_arr[(xx < split_x - 1.0) & ~((yy < hip_top_y) & (xx >= split_x - 4.0))] = 0
    return Image.fromarray(r_arr, "RGBA"), Image.fromarray(l_arr, "RGBA")


def parse_n_layers(prompt_text: str, default: int = 11) -> int:
    for line in prompt_text.splitlines():
        if line.strip().lower().startswith("number of layers:"):
            return int(line.split(":", 1)[1].strip())
    return default


def strip_near_white(im: Image.Image, threshold: int = 248) -> Image.Image:
    arr = np.array(im.convert("RGBA"))
    rgb = arr[..., :3].astype(np.float32)
    white = (rgb[..., 0] >= threshold) & (rgb[..., 1] >= threshold) & (rgb[..., 2] >= threshold)
    arr[white, 3] = 0
    return Image.fromarray(arr, "RGBA")


def layer_pivot(im: Image.Image) -> tuple[float, float]:
    arr = np.array(im.convert("RGBA"))
    mask = arr[..., 3] > 20
    if not mask.any():
        return im.width / 2.0, im.height / 2.0
    ys, xs = np.where(mask)
    return float(xs.mean()), float(ys.mean())


def build_standard_cutout_layers(
    s1_imgs: list[Image.Image],
    W: int,
    H: int,
    stem: str,
    seed: int,
    *,
    split_backhair_ribbons: bool = False,
    include_background: bool = False,
) -> list[tuple[str, Image.Image]]:
    def get_s1(idx: int) -> Image.Image:
        return s1_imgs[idx] if idx < len(s1_imgs) else Image.new("RGBA", (W, H), (0, 0, 0, 0))

    final_layers: list[tuple[str, Image.Image]] = []

    def add_if_nonempty(name: str, im: Image.Image, min_px: int = 10) -> None:
        if opaque_count(im, thresh=15) >= min_px:
            final_layers.append((name, im))

    add_if_nonempty("Front_Hair", get_s1(0))
    eyes_im = get_s1(1)
    ok_lr, mid = has_disconnected_lr_pair(eyes_im, min_area=20)
    if ok_lr:
        eR, eL = split_lr_img(eyes_im, mid)
        add_if_nonempty("Eye_Brow_R", eR)
        add_if_nonempty("Eye_Brow_L", eL)
    else:
        add_if_nonempty("Eyes_and_Eyebrows", eyes_im)

    add_if_nonempty("Nose", get_s1(2), min_px=5)
    add_if_nonempty("Mouth", get_s1(3), min_px=5)
    add_if_nonempty("Head_Base", get_s1(4))
    add_if_nonempty("Torso_Topwear", get_s1(5))

    arms_im = get_s1(6)
    if opaque_count(arms_im) >= 100:
        arms_in_name = f"rig_sub_arms_{stem}.png"
        composite_on_white(arms_im, COMFY_ROOT / "input" / arms_in_name)
        a_files = run_comfy_decompose(arms_in_name, STAGE2_ARMS_PROMPT, 4, W, H, f"{stem}_s2_arms", seed=seed)
        hands_im = Image.open(a_files[1]).convert("RGBA")
        forearms_ai = Image.open(a_files[2]).convert("RGBA")
        uppers_ai = Image.open(a_files[3]).convert("RGBA")
        shaft_full = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        shaft_full.alpha_composite(uppers_ai)
        shaft_full.alpha_composite(forearms_ai)
        ok_arm_lr, arm_mid = has_disconnected_lr_pair(arms_im, min_area=100)
        if not ok_arm_lr:
            arm_mid = W // 2
        hand_R, hand_L = split_lr_img(hands_im, arm_mid)
        shaft_R, shaft_L = split_lr_img(shaft_full, arm_mid)
        upper_R, fore_R = split_arm_at_elbow(shaft_R, hand_R, side="R")
        upper_L, fore_L = split_arm_at_elbow(shaft_L, hand_L, side="L")
        add_if_nonempty("Hand_R", hand_R)
        add_if_nonempty("Forearm_R", fore_R)
        add_if_nonempty("UpperArm_R", upper_R)
        add_if_nonempty("Hand_L", hand_L)
        add_if_nonempty("Forearm_L", fore_L)
        add_if_nonempty("UpperArm_L", upper_L)

    thigh_R = shin_R = thigh_L = shin_L = None
    pelvis_im = None
    bottom_im = get_s1(7)
    if opaque_count(bottom_im) >= 100:
        pants_in_name = f"rig_sub_pants_{stem}.png"
        composite_on_white(bottom_im, COMFY_ROOT / "input" / pants_in_name)
        p_files = run_comfy_decompose(pants_in_name, STAGE2_PANTS_PROMPT, 3, W, H, f"{stem}_s2_pants", seed=seed)
        pant_R_raw = Image.open(p_files[1]).convert("RGBA")
        pant_L_raw = Image.open(p_files[2]).convert("RGBA")
        pant_R, pant_L = ensure_split_pant_legs(bottom_im, pant_R_raw, pant_L_raw)
        thigh_R, shin_R = split_leg_at_knee(pant_R)
        thigh_L, shin_L = split_leg_at_knee(pant_L)
        pelvis_im = build_pelvis_bridge(bottom_im)

    legs_im = get_s1(8)
    calf_R = foot_R = calf_L = foot_L = None
    ok_leg_lr, leg_mid = has_disconnected_lr_pair(legs_im, min_area=50)
    if ok_leg_lr:
        lR, lL = split_lr_img(legs_im, leg_mid)
        calf_R, foot_R = split_foot_at_ankle(lR)
        calf_L, foot_L = split_foot_at_ankle(lL)
        # Merge exposed lower calf/cuff cleanly underneath each knee-to-ankle Shin so knee->ankle is continuous
        if shin_R is not None:
            merged_R = calf_R.copy()
            merged_R.alpha_composite(shin_R)
            shin_R = merged_R
            calf_R = None
        if shin_L is not None:
            merged_L = calf_L.copy()
            merged_L.alpha_composite(shin_L)
            shin_L = merged_L
            calf_L = None

    if pelvis_im is not None:
        add_if_nonempty("Pelvis_Bridge", pelvis_im)
    if thigh_R is not None:
        add_if_nonempty("Thigh_R", thigh_R)
    if shin_R is not None:
        add_if_nonempty("Shin_R", shin_R)
    if thigh_L is not None:
        add_if_nonempty("Thigh_L", thigh_L)
    if shin_L is not None:
        add_if_nonempty("Shin_L", shin_L)

    if ok_leg_lr:
        if calf_R is not None:
            add_if_nonempty("LowerLeg_Calf_R", calf_R)
        add_if_nonempty("Foot_Shoe_R", foot_R)
        if calf_L is not None:
            add_if_nonempty("LowerLeg_Calf_L", calf_L)
        add_if_nonempty("Foot_Shoe_L", foot_L)
    else:
        add_if_nonempty("Legs_and_Footwear", legs_im)

    backhair_im = get_s1(9)
    if opaque_count(backhair_im) >= 50:
        if split_backhair_ribbons:
            bh_in_name = f"rig_sub_backhair_{stem}.png"
            composite_on_white(backhair_im, COMFY_ROOT / "input" / bh_in_name)
            h_files = run_comfy_decompose(bh_in_name, STAGE2_BACKHAIR_PROMPT, 3, W, H, f"{stem}_s2_hair", seed=seed)
            for group_name, fpath in [("Hair_Bun", h_files[1]), ("Hair_Ribbon", h_files[2])]:
                gim = Image.open(fpath).convert("RGBA")
                ok_h, h_mid = has_disconnected_lr_pair(gim, min_area=40)
                if ok_h:
                    gR, gL = split_lr_img(gim, h_mid)
                    add_if_nonempty(f"{group_name}_R", gR)
                    add_if_nonempty(f"{group_name}_L", gL)
                else:
                    add_if_nonempty(group_name, gim)
        else:
            ok_h, h_mid = has_disconnected_lr_pair(backhair_im, min_area=50)
            if ok_h:
                hR, hL = split_lr_img(backhair_im, h_mid)
                add_if_nonempty("Back_Hair_R", hR)
                add_if_nonempty("Back_Hair_L", hL)
            else:
                add_if_nonempty("Back_Hair", backhair_im)

    if include_background:
        add_if_nonempty("Background", get_s1(10))
    return final_layers


def build_backview_cutout_layers(
    s1_imgs: list[Image.Image],
    W: int,
    H: int,
    stem: str,
    seed: int,
) -> list[tuple[str, Image.Image]]:
    def get_s1(idx: int) -> Image.Image:
        return s1_imgs[idx] if idx < len(s1_imgs) else Image.new("RGBA", (W, H), (0, 0, 0, 0))

    final_layers: list[tuple[str, Image.Image]] = []

    def add_if_nonempty(name: str, im: Image.Image, min_px: int = 10) -> None:
        if opaque_count(im, thresh=15) >= min_px:
            final_layers.append((name, im))

    backhair_im = get_s1(0)
    ok_h, h_mid = has_disconnected_lr_pair(backhair_im, min_area=40)
    if ok_h:
        hR, hL = split_lr_img(backhair_im, h_mid)
        add_if_nonempty("Back_Hair_R", hR)
        add_if_nonempty("Back_Hair_L", hL)
    else:
        add_if_nonempty("Back_Hair", backhair_im)

    eyes_im = get_s1(1)
    ok_lr, mid = has_disconnected_lr_pair(eyes_im, min_area=12)
    if ok_lr:
        eR, eL = split_lr_img(eyes_im, mid)
        add_if_nonempty("Eye_Brow_R", eR)
        add_if_nonempty("Eye_Brow_L", eL)
    else:
        add_if_nonempty("Eyes_and_Eyebrows", eyes_im)

    add_if_nonempty("Nose", get_s1(2), min_px=4)
    add_if_nonempty("Mouth", get_s1(3), min_px=4)
    add_if_nonempty("Head_Base", get_s1(4))
    add_if_nonempty("Torso_Topwear", get_s1(5))

    arms_im = get_s1(6)
    if opaque_count(arms_im) >= 80:
        arms_in_name = f"rig_sub_arms_{stem}.png"
        composite_on_white(arms_im, COMFY_ROOT / "input" / arms_in_name)
        a_files = run_comfy_decompose(arms_in_name, STAGE2_ARMS_PROMPT, 4, W, H, f"{stem}_s2_arms", seed=seed)
        hands_im = Image.open(a_files[1]).convert("RGBA")
        forearms_ai = Image.open(a_files[2]).convert("RGBA")
        uppers_ai = Image.open(a_files[3]).convert("RGBA")
        shaft_full = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        shaft_full.alpha_composite(uppers_ai)
        shaft_full.alpha_composite(forearms_ai)
        ok_arm_lr, arm_mid = has_disconnected_lr_pair(arms_im, min_area=60)
        if not ok_arm_lr:
            arm_mid = W // 2
        hand_R, hand_L = split_lr_img(hands_im, arm_mid)
        shaft_R, shaft_L = split_lr_img(shaft_full, arm_mid)
        upper_R, fore_R = split_arm_at_elbow(shaft_R, hand_R, side="R")
        upper_L, fore_L = split_arm_at_elbow(shaft_L, hand_L, side="L")
        add_if_nonempty("Hand_R", hand_R)
        add_if_nonempty("Forearm_R", fore_R)
        add_if_nonempty("UpperArm_R", upper_R)
        add_if_nonempty("Hand_L", hand_L)
        add_if_nonempty("Forearm_L", fore_L)
        add_if_nonempty("UpperArm_L", upper_L)

    bottom_im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bottom_im.alpha_composite(get_s1(7))
    bottom_im.alpha_composite(get_s1(8))
    if opaque_count(bottom_im) >= 120:
        pants_in_name = f"rig_sub_pants_{stem}.png"
        composite_on_white(bottom_im, COMFY_ROOT / "input" / pants_in_name)
        p_files = run_comfy_decompose(pants_in_name, STAGE2_PANTS_PROMPT, 3, W, H, f"{stem}_s2_pants", seed=seed)
        add_if_nonempty("Pant_Leg_R", Image.open(p_files[1]).convert("RGBA"))
        add_if_nonempty("Pant_Leg_L", Image.open(p_files[2]).convert("RGBA"))
        add_if_nonempty("Pelvis_Bridge", build_pelvis_bridge(bottom_im))
    else:
        add_if_nonempty("Hips_Buttocks", get_s1(7))
        legs_im = get_s1(8)
        ok_leg_lr, leg_mid = has_disconnected_lr_pair(legs_im, min_area=50)
        if ok_leg_lr:
            lR, lL = split_lr_img(legs_im, leg_mid)
            add_if_nonempty("Stocking_Leg_R", lR)
            add_if_nonempty("Stocking_Leg_L", lL)
        else:
            add_if_nonempty("Stocking_Legs", legs_im)

    return final_layers


def build_mini_cutout_layers_jointed(
    s1_imgs: list[Image.Image],
    W: int,
    H: int,
    stem: str,
    seed: int,
) -> list[tuple[str, Image.Image]]:
    """Head/torso plus per-side upper arm, forearm, hand, thigh, lower leg when possible."""
    def get_s1(idx: int) -> Image.Image:
        return s1_imgs[idx] if idx < len(s1_imgs) else Image.new("RGBA", (W, H), (0, 0, 0, 0))

    final_layers: list[tuple[str, Image.Image]] = []

    def add_if_nonempty(name: str, im: Image.Image, min_px: int = 4) -> None:
        if opaque_count(im, thresh=12) >= min_px:
            final_layers.append((name, im))

    add_if_nonempty("Head", get_s1(0))
    add_if_nonempty("Torso", get_s1(1))

    arms_im = get_s1(2)
    if opaque_count(arms_im) >= 40:
        arms_in = f"rig_sub_arms_{stem}.png"
        composite_on_white(arms_im, COMFY_ROOT / "input" / arms_in)
        a_files = run_comfy_decompose(arms_in, STAGE2_ARMS_PROMPT, 4, W, H, f"{stem}_s2_arms", seed=seed)
        hands_im = Image.open(a_files[1]).convert("RGBA")
        forearms_ai = Image.open(a_files[2]).convert("RGBA")
        uppers_ai = Image.open(a_files[3]).convert("RGBA")
        shaft = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        shaft.alpha_composite(uppers_ai)
        shaft.alpha_composite(forearms_ai)
        ok_arm_lr, arm_mid = has_disconnected_lr_pair(arms_im, min_area=8)
        if not ok_arm_lr:
            arm_mid = W // 2
        hand_R, hand_L = split_lr_img(hands_im, arm_mid)
        shaft_R, shaft_L = split_lr_img(shaft, arm_mid)
        upper_R, fore_R = split_arm_at_elbow(shaft_R, hand_R, side="R")
        upper_L, fore_L = split_arm_at_elbow(shaft_L, hand_L, side="L")
        add_if_nonempty("Hand_R", hand_R, min_px=3)
        add_if_nonempty("Forearm_R", fore_R, min_px=3)
        add_if_nonempty("UpperArm_R", upper_R, min_px=3)
        add_if_nonempty("Hand_L", hand_L, min_px=3)
        add_if_nonempty("Forearm_L", fore_L, min_px=3)
        add_if_nonempty("UpperArm_L", upper_L, min_px=3)
    else:
        ok_a, mid_a = has_disconnected_lr_pair(arms_im, min_area=6)
        if ok_a:
            aR, aL = split_lr_img(arms_im, mid_a)
            add_if_nonempty("Arm_R", aR, min_px=3)
            add_if_nonempty("Arm_L", aL, min_px=3)
        elif opaque_count(arms_im) >= 4:
            add_if_nonempty("Arms", arms_im)

    legs_im = get_s1(3)
    if opaque_count(legs_im) >= 40:
        pants_in = f"rig_sub_pants_{stem}.png"
        composite_on_white(legs_im, COMFY_ROOT / "input" / pants_in)
        p_files = run_comfy_decompose(pants_in, STAGE2_PANTS_PROMPT, 3, W, H, f"{stem}_s2_pants", seed=seed)
        add_if_nonempty("Thigh_R", Image.open(p_files[1]).convert("RGBA"), min_px=3)
        add_if_nonempty("Thigh_L", Image.open(p_files[2]).convert("RGBA"), min_px=3)
        add_if_nonempty("Pelvis_Bridge", build_pelvis_bridge(legs_im), min_px=3)
    else:
        ok_l, mid_l = has_disconnected_lr_pair(legs_im, min_area=6)
        if ok_l:
            lR, lL = split_lr_img(legs_im, mid_l)
            add_if_nonempty("Leg_R", lR, min_px=3)
            add_if_nonempty("Leg_L", lL, min_px=3)
        elif opaque_count(legs_im) >= 4:
            add_if_nonempty("Legs", legs_im)

    return final_layers


def build_scene_a_joint_layers(
    ponytail: Image.Image,
    face: Image.Image,
    shirt: Image.Image,
    hips: Image.Image,
    thighs: Image.Image,
    leg_l: Image.Image,
    leg_r: Image.Image,
    W: int,
    H: int,
    stem: str,
    seed: int,
) -> list[tuple[str, Image.Image]]:
    final_layers: list[tuple[str, Image.Image]] = []

    def add(name: str, im: Image.Image, min_px: int = 10) -> None:
        if opaque_count(im) >= min_px:
            final_layers.append((name, im))

    ok_h, h_mid = has_disconnected_lr_pair(ponytail, min_area=40)
    if ok_h:
        hR, hL = split_lr_img(ponytail, h_mid)
        add("Back_Hair_R", hR)
        add("Back_Hair_L", hL)
    else:
        add("Back_Hair", ponytail)

    ok_e, e_mid = has_disconnected_lr_pair(face, min_area=15)
    if ok_e:
        eR, eL = split_lr_img(face, e_mid)
        add("Face_R", eR)
        add("Face_L", eL)
    else:
        add("Face", face)

    add("Torso_Shirt", shirt)

    bottom = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bottom.alpha_composite(hips)
    bottom.alpha_composite(thighs)
    if opaque_count(bottom) >= 120:
        pants_in = f"rig_sub_pants_{stem}.png"
        composite_on_white(bottom, COMFY_ROOT / "input" / pants_in)
        p_files = run_comfy_decompose(pants_in, STAGE2_PANTS_PROMPT, 3, W, H, f"{stem}_s2_pants", seed=seed)
        add("Pant_Leg_R", Image.open(p_files[1]).convert("RGBA"))
        add("Pant_Leg_L", Image.open(p_files[2]).convert("RGBA"))
        add("Pelvis_Bridge", build_pelvis_bridge(bottom))
    else:
        add("Hips_Buttocks", hips)
        add("Thighs_Stockings", thighs)

    add("LowerLeg_L", leg_l, min_px=8)
    add("LowerLeg_R", leg_r, min_px=8)
    return final_layers


def build_mini_cutout_layers(s1_imgs: list[Image.Image], W: int, H: int) -> list[tuple[str, Image.Image]]:
    def get_s1(idx: int) -> Image.Image:
        return s1_imgs[idx] if idx < len(s1_imgs) else Image.new("RGBA", (W, H), (0, 0, 0, 0))

    final_layers: list[tuple[str, Image.Image]] = []

    def add_if_nonempty(name: str, im: Image.Image, min_px: int = 4) -> None:
        if opaque_count(im, thresh=12) >= min_px:
            final_layers.append((name, im))

    add_if_nonempty("Head", get_s1(0))
    add_if_nonempty("Torso", get_s1(1))
    arms_im = get_s1(2)
    ok_a, mid_a = has_disconnected_lr_pair(arms_im, min_area=8)
    if ok_a:
        aR, aL = split_lr_img(arms_im, mid_a)
        add_if_nonempty("Arm_R", aR)
        add_if_nonempty("Arm_L", aL)
    else:
        add_if_nonempty("Arms", arms_im)
    legs_im = get_s1(3)
    ok_l, mid_l = has_disconnected_lr_pair(legs_im, min_area=8)
    if ok_l:
        lR, lL = split_lr_img(legs_im, mid_l)
        add_if_nonempty("Leg_R", lR)
        add_if_nonempty("Leg_L", lL)
    else:
        add_if_nonempty("Legs", legs_im)
    add_if_nonempty("Expression_Marks", get_s1(4), min_px=3)
    return final_layers


def export_cutout_rig_package(
    final_layers: list[tuple[str, Image.Image]],
    out_dir: Path,
    stem: str,
    *,
    layer_prefix: str = "",
    white_key: bool = True,
) -> tuple[list[tuple[str, Path]], Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    numbered_layers: list[tuple[str, Image.Image]] = []
    png_paths: list[str] = []
    psd_names: list[str] = []
    for idx, (base_name, im) in enumerate(final_layers, start=1):
        if white_key:
            im = strip_near_white(im)
        label = f"{layer_prefix}L{idx:02d}_{base_name}"
        p = out_dir / f"{label}.png"
        im.save(p)
        numbered_layers.append((label, im))
        png_paths.append(str(p))
        psd_names.append(label)

    restack = Image.new("RGBA", numbered_layers[0][1].size if numbered_layers else (64, 64), (0, 0, 0, 0))
    for _, im in reversed(numbered_layers):
        restack.alpha_composite(im)
    restack.save(out_dir / "00_Restacked_Verification.png")

    psd_out = out_dir / f"{stem}_cutout_rig_{len(numbered_layers)}layers.psd"
    cmd = [
        str(VENV_PYTHON),
        str(PSD_SCRIPT),
        *png_paths,
        "--names",
        ",".join(psd_names),
        "-o",
        str(psd_out),
        "--verify",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(res.stdout.strip(), flush=True)
    sheet_out = out_dir / "preview_sheet.png"
    make_preview_sheet(restack.convert("RGB"), numbered_layers, sheet_out)
    saved = [(label, Path(p)) for label, p in zip(psd_names, png_paths)]
    return saved, psd_out


def live2d_bone_spec(layer_labels: list[str], pivots: dict[str, tuple[float, float]]) -> dict:
    bones: dict[str, dict] = {}
    parents = {
        "Head_Base": "Torso_Topwear",
        "Nose": "Head_Base",
        "Mouth": "Head_Base",
        "Eyes_and_Eyebrows": "Head_Base",
        "Eye_Brow_R": "Head_Base",
        "Eye_Brow_L": "Head_Base",
        "Torso_Topwear": "Pelvis_Bridge",
        "UpperArm_R": "Torso_Topwear",
        "Forearm_R": "UpperArm_R",
        "Hand_R": "Forearm_R",
        "UpperArm_L": "Torso_Topwear",
        "Forearm_L": "UpperArm_L",
        "Hand_L": "Forearm_L",
        "Pelvis_Bridge": None,
        "Thigh_R": "Pelvis_Bridge",
        "Shin_R": "Thigh_R",
        "Foot_Shoe_R": "Shin_R",
        "Thigh_L": "Pelvis_Bridge",
        "Shin_L": "Thigh_L",
        "Foot_Shoe_L": "Shin_L",
        "Pant_Leg_R": "Pelvis_Bridge",
        "Pant_Leg_L": "Pelvis_Bridge",
        "LowerLeg_Shoe_R": "Pant_Leg_R",
        "LowerLeg_Shoe_L": "Pant_Leg_L",
        "Hair_Bun_R": "Head_Base",
        "Hair_Bun_L": "Head_Base",
        "Hair_Bun": "Head_Base",
        "Hair_Ribbon_R": "Head_Base",
        "Hair_Ribbon_L": "Head_Base",
        "Hair_Ribbon": "Head_Base",
        "Stocking_Leg_R": "Pelvis_Bridge",
        "Stocking_Leg_L": "Pelvis_Bridge",
        "Back_Hair": "Head_Base",
        "Back_Hair_R": "Head_Base",
        "Back_Hair_L": "Head_Base",
        "Front_Hair": "Head_Base",
        "Torso": "Pelvis_Bridge",
        "Head": "Torso",
        "Arm_R": "Torso",
        "Arm_L": "Torso",
        "Leg_R": "Pelvis_Bridge",
        "Leg_L": "Pelvis_Bridge",
        "Arms": "Torso",
        "Legs": "Pelvis_Bridge",
        "Hips_Buttocks": "Pelvis_Bridge",
        "Expression_Marks": "Head",
    }
    root = None
    for label in layer_labels:
        for part, parent in parents.items():
            if part in label:
                bones[label] = {"parent": parent, "pivot": list(pivots.get(label, (0.0, 0.0)))}
                if parent is None and root is None:
                    root = label
                break
        else:
            bones[label] = {"parent": None, "pivot": list(pivots.get(label, (0.0, 0.0)))}
            if root is None:
                root = label
    return {"root": root, "bones": bones}


def make_preview_sheet(restack: Image.Image, layers: list[tuple[str, Image.Image]], out_path: Path) -> None:
    items = [("00_Restacked_All", restack)] + layers
    n = len(items)
    cols = 6 if n > 18 else (5 if n > 12 else 4)
    rows = math.ceil(n / cols)
    tile, pad, lh = 240, 8, 24

    def checker(w: int, h: int, cell: int = 10) -> Image.Image:
        yy, xx = np.indices((h, w))
        grid = ((xx // cell) + (yy // cell)) % 2
        return Image.fromarray(np.repeat(np.where(grid[..., None] == 0, 228, 196).astype(np.uint8), 3, axis=2), mode="RGB")

    sheet = Image.new("RGB", (cols * (tile + pad) + pad, rows * (tile + lh + pad) + pad), (26, 28, 34))
    draw = ImageDraw.Draw(sheet)
    for idx, (title, im) in enumerate(items):
        tw, th = im.size
        scale = min(tile / tw, tile / th)
        nw, nh = max(1, int(round(tw * scale))), max(1, int(round(th * scale)))
        im_s = im.convert("RGBA").resize((nw, nh), Image.LANCZOS)
        chk = checker(tile, tile)
        ox, oy = (tile - nw) // 2, (tile - nh) // 2
        chk.paste(im_s, (ox, oy), im_s)
        r_i, c_i = divmod(idx, cols)
        x = pad + c_i * (tile + pad)
        y = pad + r_i * (tile + lh + pad)
        sheet.paste(chk, (x, y))
        draw.text((x + 4, y + tile + 4), title[:26], fill=(240, 240, 240))
    sheet.save(out_path)


def main() -> int:
    global ACTIVE_SPEED_MODE
    parser = argparse.ArgumentParser(description="Default Ming-Image-0.2 independent-limb cutout rigging pipeline.")
    parser.add_argument("image", type=Path, help="Input T-pose / 2D character image (.png/.jpg/.webp)")
    parser.add_argument("--size", type=int, default=768, help="Target working bucket size (default: 768; use 512 for faster drafts)")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42)")
    parser.add_argument(
        "--speed",
        choices=["exact", "balanced", "turbo", "ultra"],
        default=ACTIVE_SPEED_MODE,
        help="Speed preset: exact (Lossless, default), balanced (~1.5x, 49 dB), turbo (~2x, 46 dB), ultra (~3.7x TaylorSeer, 41 dB)",
    )
    parser.add_argument("--prompt", type=Path, help="Optional custom Stage-1 layer prompt file")
    parser.add_argument("--split-backhair-ribbons", action="store_true", help="Also run AI pass to separate back hair buns vs ribbons/tails")
    parser.add_argument("--output-dir", type=Path, help="Custom output folder (defaults to F:\\ComfyUI-MingImage\\output\\<stem>_cutout_rig)")
    args = parser.parse_args()

    ACTIVE_SPEED_MODE = args.speed

    src_path = args.image.resolve()
    if not src_path.exists():
        print(f"ERROR: Image not found: {src_path}", file=sys.stderr)
        return 1

    stem = src_path.stem
    out_dir = args.output_dir.resolve() if args.output_dir else (COMFY_ROOT / "output" / f"{stem}_cutout_rig")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy input into ComfyUI/input/
    src_im = Image.open(src_path).convert("RGB")
    W, H = compute_working_size(src_im.width, src_im.height, args.size)
    in_name = f"rig_in_{stem}.png"
    src_im.save(COMFY_ROOT / "input" / in_name)
    print(f"[Rig] Input: {src_path.name} ({src_im.width}x{src_im.height}) -> working size {W}x{H}", flush=True)

    stage1_prompt = args.prompt.read_text(encoding="utf-8") if args.prompt else DEFAULT_STAGE1_PROMPT
    n_stage1 = parse_n_layers(stage1_prompt, 11)

    temp_proc = ensure_comfy_server()
    try:
        s1_files = run_comfy_decompose(in_name, stage1_prompt, n_stage1, W, H, f"{stem}_s1", seed=args.seed)
        s1_imgs = [Image.open(p).convert("RGBA") for p in s1_files[1:]]
        final_layers = build_standard_cutout_layers(
            s1_imgs, W, H, stem, args.seed, split_backhair_ribbons=args.split_backhair_ribbons, include_background=True
        )
        _, psd_out = export_cutout_rig_package(final_layers, out_dir, stem, white_key=False)
        print(f"\n[Rig] SUCCESS! {len(final_layers)} independent-limb cutout layers saved to:", flush=True)
        print(f"  PSD:     {psd_out}", flush=True)
        print(f"  PNGs:    {out_dir}", flush=True)
        return 0
    finally:
        if temp_proc is not None:
            print("[Rig] Shutting down temporary ComfyUI server...", flush=True)
            temp_proc.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
