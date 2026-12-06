@echo off
setlocal
cd /d F:\ComfyUI-MingImage

set HF_HOME=F:\ComfyUI-MingImage\.cache\huggingface
set TORCH_HOME=F:\ComfyUI-MingImage\.cache\torch
set TMP=F:\ComfyUI-MingImage\.cache\tmp
set TEMP=F:\ComfyUI-MingImage\.cache\tmp
if not exist "%TEMP%" mkdir "%TEMP%"

if "%~1"=="" (
    echo ====================================================================
    echo  Ming-Image-0.2 Default Independent-Limb Cutout Rigging Pipeline
    echo ====================================================================
    echo.
    echo  Drag and drop ANY T-pose / 2D character image onto this .bat file,
    echo  or run from terminal:
    echo.
    echo    rig_character.bat path\to\character.png
    echo    rig_character.bat path\to\character.png --speed balanced
    echo    rig_character.bat path\to\character.png --speed turbo
    echo    rig_character.bat path\to\character.png --size 512 --speed turbo
    echo    rig_character.bat path\to\character.png --split-backhair-ribbons
    echo.
    pause
    exit /b 1
)

F:\ComfyUI-MingImage\.venv\Scripts\python.exe F:\ComfyUI-MingImage\scripts\rig_character_default.py %*
echo.
pause
