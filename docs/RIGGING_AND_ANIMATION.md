# Rigging and Animation Guide

This guide explains how to turn a single 2D character image into an articulated cutout rig and render a realistic 2D walk cycle.

---

## 1. Cutout Rigging Pipelines

This repository includes two automated rigging scripts built on Ming-Image-0.2-Design-Layer:

| Pipeline Script | Target View | AI Passes | Output Layers | Key Articulated Joints |
| :--- | :--- | :---: | :---: | :--- |
| [scripts/rig_character_default.py](../scripts/rig_character_default.py) | Front T-pose or A-pose | `3–4` | `22–24` RGBA layers + PSD | Shoulders, elbows, wrists, pelvis, hips, knees, ankles, eyes, hair buns/ribbons |
| [scripts/rig_side_profile.py](../scripts/rig_side_profile.py) | Strict 90° side profile (facing right) | `3` | `18` RGBA layers + PSD + `rig_skeleton.json` | Near/Far shoulders, elbows, wrists, pelvis, Near/Far hips, knees, ankles, head, hair, eye |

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
