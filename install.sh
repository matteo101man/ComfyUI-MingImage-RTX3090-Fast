#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: ./install.sh /path/to/ComfyUI [--overlay]"
  exit 1
fi

COMFY_DIR="$1"
USE_OVERLAY="${2:-}"
REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"

if [ ! -d "$COMFY_DIR" ]; then
  echo "ERROR: ComfyUI directory does not exist: $COMFY_DIR"
  exit 1
fi

if [ "$USE_OVERLAY" = "--overlay" ]; then
  cp "$REPO_ROOT/comfy_overlay/comfy/supported_models.py" "$COMFY_DIR/comfy/supported_models.py"
  cp "$REPO_ROOT/comfy_overlay/comfy/ldm/lumina/model.py" "$COMFY_DIR/comfy/ldm/lumina/model.py"
  cp "$REPO_ROOT/comfy_overlay/comfy/text_encoders/ming_image.py" "$COMFY_DIR/comfy/text_encoders/ming_image.py"
  echo "Copied lossless overlay files."
else
  (cd "$COMFY_DIR" && git apply --check "$REPO_ROOT/patches/ming_lossless_rtx3090.patch" && git apply "$REPO_ROOT/patches/ming_lossless_rtx3090.patch")
  echo "Applied lossless core patch cleanly."
fi

mkdir -p "$COMFY_DIR/custom_nodes/ming_speed_presets" "$COMFY_DIR/scripts"
cp "$REPO_ROOT/custom_nodes/ming_speed_presets/__init__.py" "$COMFY_DIR/custom_nodes/ming_speed_presets/__init__.py"
cp "$REPO_ROOT/scripts/rig_character_default.py" "$COMFY_DIR/scripts/rig_character_default.py"
cp "$REPO_ROOT/scripts/layers_to_psd.py" "$COMFY_DIR/scripts/layers_to_psd.py"

echo "Done. Start ComfyUI and use 'Ming-Image Speed Preset' for Balanced Fast or Turbo Fast."
