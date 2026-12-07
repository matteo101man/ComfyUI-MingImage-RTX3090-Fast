# Rigging and Animation Guide

This guide explains how to turn a single 2D character image into an articulated cutout rig and render a realistic 2D walk cycle.

---

## 1. Cutout Rigging Pipelines

This repository includes two automated rigging scripts built on Ming-Image-0.2-Design-Layer:

| Pipeline Script | Target View | AI Passes | Output Layers | Key Articulated Joints |
| :--- | :--- | :---: | :---: | :--- |
| [scripts/rig_character_default.py](../scripts/rig_character_default.py) | Front T-pose or A-pose | `3–4` | `22–24` RGBA layers + PSD | Shoulders, elbows, wrists, pelvis, hips, knees, ankles, eyes, hair |
| [scripts/rig_side_profile.py](../scripts/rig_side_profile.py) | Strict 90° side profile (facing right) | `3` | `18` RGBA layers + PSD + `rig_skeleton.json` | Near/Far shoulders, elbows, wrists, pelvis, Near/Far hips, knees, ankles, head, hair, eye |
| [scripts/rig_hand_fingers.py](../scripts/rig_hand_fingers.py) | High-res open palm hand (left or right) | `0` (lossless CV) | `12` RGBA layers + PSD + `hand_skeleton.json` | Wrist, Thumb (CMC + IP), Index/Middle/Ring/Pinky (MCP + PIP) |
| [scripts/rig_mouth_phonemes.py](../scripts/rig_mouth_phonemes.py) | 6-panel side-profile viseme sheet | `1` (head/neck split) | `7` aligned visemes + PSD + `phoneme_map.json` | `closed`, `open`, `wide`, `pucker`, `bite`, `tongue`, `closed_blink` |

### How Joint Splitting Works

1. **Stage 1 (Full-Body Semantic Split):** Ming-Image decomposes the character into clean base parts (hair, eyes, head, torso, arms, legs, footwear, and background) and inpaints occluded regions behind foreground limbs.
2. **Stage 2 (Limb Sub-Decomposition):** Ming-Image runs targeted sub-passes on isolated arms, pants, or back hair to separate hands from sleeves, left from right pant legs, and hair buns from ribbons.
3. **Circular Joint-Cap Overlaps:** Each elbow, knee, and ankle split adds a circular joint cap centered on the bone pivot. Adjacent parts stay seamless when bones rotate through wide angles.
4. **Lossless PSD and Skeleton Export:** [scripts/layers_to_psd.py](../scripts/layers_to_psd.py) packs all RGBA layers into a verified `.psd` file for Live2D, Spine, Moho, Photoshop, or Unity 2D. [scripts/rig_side_profile.py](../scripts/rig_side_profile.py) also writes `rig_skeleton.json` with measured pixel pivots and limb rest angles.

---

## 2. Realistic 2D Forward-Kinematics (FK) Walk Animator

[scripts/animate_side_walk.py](../scripts/animate_side_walk.py) reads the 18 side-profile layers and `rig_skeleton.json` to drive a 14-bone skeletal hierarchy.

### Bone Hierarchy

```text
pelvis
├── torso
│   ├── head
│   │   ├── eye_brow (subtle blink)
│   │   └── hair (phase-lagged micro-bounce)
│   ├── sh_near -> el_near -> wr_near
│   └── sh_far  -> el_far  -> wr_far
├── hip_near -> knee_near -> ank_near
└── hip_far  -> knee_far  -> ank_far
```

### Biomechanical Gait Rules

- **C² Periodic 8-Phase Gait Splines:** Hip, knee, and ankle curves follow the 8 standard human walk phases (`Contact`, `Down`, `Passing`, `Push-Off`, and mirrored left-leg phases).
- **Anatomical Joint Constraints:** Knees only flex backward (`>= 0°`, up to `50°` during swing clearance). Elbows only flex forward (`10°–32°` with natural phase lag).
- **Automatic Rest-Angle Calibration:** The animator measures each limb and shoe rest angle from the rig itself so left and right strides stay symmetric even when the source pose is mid-stride.
- **Exact Ground-Contact Solver:** On every frame, the solver places the lowest shoe sole point directly on the floor line. This produces natural double-frequency hip bounce with zero floating and zero floor clipping.
- **Parallax Ground Motion:** Floor markers scroll backward at the planted foot stride velocity, and the contact shadow tracks the midpoint between both feet.
- **Opposite Arm Swing and Head Stabilization:** Arms swing opposite to the legs with delayed elbow and wrist follow-through. The head counter-rotates against torso pitch so the gaze stays level.

---

## 3. End-to-End Commands

### Step 1: Rig a 90° Side-Profile Character

```powershell
python scripts/rig_side_profile.py path\to\side_character.png --size 512 --speed turbo --output-dir output\my_side_rig
```

This runs 3 `Turbo Fast (~2x)` passes in `~87 s` on an RTX 3090 and outputs `L01..L18` PNGs, `preview_sheet.png`, a verified 18-layer `.psd`, and `rig_skeleton.json`.

### Step 2: Render the Walk Cycle

```powershell
python scripts/animate_side_walk.py output\my_side_rig
```

Outputs inside `output\my_side_rig\animations\`:
- `spiky_man_walk_cycle.gif` — Seamless 30 FPS looping GIF.
- `spiky_man_walk_cycle.mp4` — Smooth 60 FPS H.264 video (when PyAV is installed).
- `walk_cycle_8phases.png` — 8-phase gait inspection contact sheet.

---

## 4. Individual Finger Rigging and Fist Animation

### Why a Dedicated Hand Rig Works Better

In a `512×512` full-body frame, a single finger is only ~4 pixels wide. A dedicated high-resolution close-up gives each finger 25–45 pixels of width so every knuckle and crease stays crisp.

[scripts/rig_hand_fingers.py](../scripts/rig_hand_fingers.py) isolates the palm with an Euclidean distance-transform opening sweep, separates all 5 digits without diffusion ghosting, auto-detects left vs right hand thumb placement, and splits each digit along its PCA axis into `Proximal` and `Distal` phalanges with circular MCP/PIP joint caps.

### Fist Clench and Release Rules

[scripts/animate_hand_fist.py](../scripts/animate_hand_fist.py) drives all 11 hand joints through a smooth `0.0 -> 1.0 -> 0.0` loop:

- **Adduction:** Splayed fingers rotate inward toward vertical and tuck side-by-side to close finger gaps.
- **3D Phalanx Foreshortening:** Proximal phalanges shorten smoothly into the top knuckle ridge while distal phalanges fold downward over the palm.
- **Staggered Order:** On clench, `Pinky -> Ring -> Middle -> Index` fold first, and `Thumb` sweeps across the front of Index and Middle last to lock the fist. On release, `Thumb` unhooks first before the fingers unfurl.

### Commands

```powershell
# 1. Split open hand into 12 articulated RGBA layers + verified PSD + hand_skeleton.json
python scripts/rig_hand_fingers.py path\to\open_hand.png --size 512 --output-dir output\my_hand_rig

# 2. Render Open Hand <-> Clenched Fist animation (GIF, 60 FPS MP4, 6-stage sheet)
python scripts/animate_hand_fist.py output\my_hand_rig
```

---

## 5. Mouth Phoneme (Viseme) Lip-Sync Rigging

[scripts/rig_mouth_phonemes.py](../scripts/rig_mouth_phonemes.py) builds a jitter-free 7-viseme mouth rig compatible with standard English ARPAbet phonemes and audio cue timelines (`[(time_sec, viseme)]`):

| Viseme ID | Mapped Phonemes (ARPAbet) | Mouth Shape |
| :--- | :--- | :--- |
| `closed` | `REST`, `SIL`, `M`, `B`, `P` | Lips closed, eye open |
| `open` | `AA`, `AE`, `AH`, `AO`, `AW`, `AY`, `K`, `G`, `HH` | Wide open jaw showing teeth and mouth interior |
| `wide` | `IY`, `IH`, `EY`, `EH`, `S`, `Z`, `SH`, `CH`, `JH`, `Y` | Wide grin with clenched teeth |
| `pucker` | `UW`, `UH`, `OW`, `OY`, `W`, `R` | Small rounded puckered lips |
| `bite` | `F`, `V` | Upper teeth resting on lower lip |
| `tongue` | `L`, `TH`, `DH`, `T`, `D`, `N`, `NG` | Open mouth with tongue tip behind upper teeth |
| `closed_blink` | Blink override | Lips closed, eye shut |

### Command

```powershell
python scripts/rig_mouth_phonemes.py path\to\viseme_2x3_sheet.png --speed turbo --output-dir output\my_mouth_rig
```

Outputs `head_<viseme>.png`, `phoneme_map.json`, `man_phonemes_sheet.png`, `man_mouth_phonemes.gif`, a verified 7-layer `.psd`, and Ming-Image `ming_upper_head.png` / `ming_lower_jaw.png`.

---

## 6. Unified Expressive Animation (Walk + Phoneme Speech + Clenching/Opening Fists)

[scripts/animate_side_walk_expressive.py](../scripts/animate_side_walk_expressive.py) combines all three rigs directly on the walking character:

- Strips the collar from the 7 aligned viseme heads and mounts them onto the live walking `M_head` bone behind the torso turtleneck collar.
- Strips the cuff from the 12-layer hand rig, renders each frame's finger-curl state onto a transparent RGBA buffer, and mounts both hands onto the live swinging `wr_near` and `wr_far` wrists inside the forearm sleeve cuffs.
- Drives walking gait, synchronized phoneme mouth switches (with blink), and staggered fist clench/release simultaneously.

### Command

```powershell
python scripts/animate_side_walk_expressive.py --body-dir output\my_side_rig --mouth-dir output\my_mouth_rig --hand-dir output\my_hand_rig
```

Outputs `man_walk_talk_fist.gif`, `man_walk_talk_fist.mp4`, and `man_walk_talk_fist_8frames.png`.
