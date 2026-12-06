param(
    [Parameter(Mandatory = $true)]
    [string]$ComfyDir,
    [switch]$UseOverlay
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not (Test-Path $ComfyDir)) {
    throw "ComfyUI directory does not exist: $ComfyDir"
}

Write-Host "Installing ComfyUI-MingImage-RTX3090-Fast into $ComfyDir ..."

if ($UseOverlay) {
    Copy-Item "$RepoRoot\comfy_overlay\comfy\supported_models.py" "$ComfyDir\comfy\supported_models.py" -Force
    Copy-Item "$RepoRoot\comfy_overlay\comfy\ldm\lumina\model.py" "$ComfyDir\comfy\ldm\lumina\model.py" -Force
    Copy-Item "$RepoRoot\comfy_overlay\comfy\text_encoders\ming_image.py" "$ComfyDir\comfy\text_encoders\ming_image.py" -Force
    Write-Host "Copied lossless overlay files."
} else {
    Push-Location $ComfyDir
    try {
        git apply --check "$RepoRoot\patches\ming_lossless_rtx3090.patch"
        git apply "$RepoRoot\patches\ming_lossless_rtx3090.patch"
        Write-Host "Applied lossless core patch cleanly."
    } catch {
        Write-Warning "git apply failed on this ComfyUI commit. Re-run with -UseOverlay to copy files directly."
        throw
    } finally {
        Pop-Location
    }
}

$NodeDst = Join-Path $ComfyDir "custom_nodes\ming_speed_presets"
New-Item -ItemType Directory -Force -Path $NodeDst | Out-Null
Copy-Item "$RepoRoot\custom_nodes\ming_speed_presets\__init__.py" "$NodeDst\__init__.py" -Force
Write-Host "Installed Ming-Image Speed Preset custom node."

$ScriptsDst = Join-Path $ComfyDir "scripts"
New-Item -ItemType Directory -Force -Path $ScriptsDst | Out-Null
Copy-Item "$RepoRoot\scripts\rig_character_default.py" "$ScriptsDst\rig_character_default.py" -Force
Copy-Item "$RepoRoot\scripts\layers_to_psd.py" "$ScriptsDst\layers_to_psd.py" -Force
Write-Host "Installed cutout rigging scripts."

Write-Host "Done. Start ComfyUI and select the 'Ming-Image Speed Preset' node if you want Balanced Fast or Turbo Fast."
