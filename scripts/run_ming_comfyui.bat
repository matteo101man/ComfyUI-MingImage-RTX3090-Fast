@echo off
setlocal
cd /d F:\ComfyUI-MingImage

set HF_HOME=F:\ComfyUI-MingImage\.cache\huggingface
set TORCH_HOME=F:\ComfyUI-MingImage\.cache\torch
set TMP=F:\ComfyUI-MingImage\.cache\tmp
set TEMP=F:\ComfyUI-MingImage\.cache\tmp
if not exist "%TEMP%" mkdir "%TEMP%"

echo ============================================================
echo  Starting ComfyUI for Ming-Image-0.2-Design-Layer (RTX 3090)
echo  Lossless RTX 3090 optimizations: ENABLED (bit-exact default)
echo  Optional fast presets: "Ming-Image Speed Preset" node
echo    - Exact (Lossless) | Balanced Fast (~1.5x) | Turbo Fast (~2x)
echo  URL: http://127.0.0.1:8188
echo ============================================================
echo.

F:\ComfyUI-MingImage\.venv\Scripts\python.exe main.py --listen 127.0.0.1 --port 8188 --auto-launch %*
pause
