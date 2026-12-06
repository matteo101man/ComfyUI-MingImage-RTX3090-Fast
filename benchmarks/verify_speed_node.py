#!/usr/bin/env python3
"""End-to-end verification of the MingImageSpeedPreset ComfyUI custom node."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

COMFY_ROOT = Path(r"F:\ComfyUI-MingImage")
os.environ["HF_HOME"] = str(COMFY_ROOT / ".cache" / "huggingface")
os.environ["TORCH_HOME"] = str(COMFY_ROOT / ".cache" / "torch")
os.environ["TMP"] = str(COMFY_ROOT / ".cache" / "tmp")
os.environ["TEMP"] = str(COMFY_ROOT / ".cache" / "tmp")
sys.path.insert(0, str(COMFY_ROOT))
sys.argv = ["main.py"]

import comfy.options
comfy.options.enable_args_parsing()
from comfy.cli_args import args as comfy_args, enables_dynamic_vram
import cuda_malloc
import comfy_aimdo.control

if enables_dynamic_vram():
    comfy_aimdo.control.init(simple_vram_headroom=None, nvml_pressure=not comfy_args.disable_nvml_pressure)

import numpy as np
import torch
from PIL import Image

import comfy.model_management as mm
import comfy.sample
import comfy.sd
import comfy.utils
import folder_paths
import node_helpers
from benchmarks.compare_modes_on_image import STAGE1_PROMPT, compute_metrics
from custom_nodes.ming_speed_presets import MingImageSpeedPreset


def main() -> int:
    dit = comfy.sd.load_diffusion_model(
        folder_paths.get_full_path_or_raise("diffusion_models", "ming_image_0.2_design_layer_yebisu_int8_bf16mix.safetensors")
    )
    clip = comfy.sd.load_clip(
        ckpt_paths=[folder_paths.get_full_path_or_raise("text_encoders", "ming_image_0.2_ling_mini_2.0_layer_yebisu_w4a8_mix.safetensors")],
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
        clip_type=comfy.sd.CLIPType.LUMINA2,
    )
    vae_sd, vae_meta = comfy.utils.load_torch_file(
        folder_paths.get_full_path_or_raise("vae", "ming_image_vae_bf16.safetensors"), return_metadata=True
    )
    vae = comfy.sd.VAE(sd=vae_sd, metadata=vae_meta)

    W = H = 512
    m_patch = dit.clone()
    slope = (1.15 - 0.5) / (4096 - 256)
    shift = (W * H / (8 * 8 * 2 * 2)) * slope + (0.5 - slope * 256)

    class ModelSamplingAdvanced(comfy.model_sampling.ModelSamplingFlux, comfy.model_sampling.CONST):
        pass

    ms = ModelSamplingAdvanced(m_patch.model.model_config)
    ms.set_parameters(shift=shift)
    m_patch.add_object_patch("model_sampling", ms)

    (m_turbo,) = MingImageSpeedPreset().apply(m_patch, "Turbo Fast (~2x)")

    pil_im = Image.open(COMFY_ROOT / "input" / "user_ref_tpose_buns.png").convert("RGB").resize((W, H), Image.LANCZOS)
    img_t = torch.from_numpy(np.array(pil_im, dtype=np.float32) / 255.0).unsqueeze(0)

    with torch.no_grad():
        torch.cuda.reset_peak_memory_stats()
        pos = clip.encode_from_tokens_scheduled(clip.tokenize(STAGE1_PROMPT, images=[img_t]))
        ref_lat = vae.encode(comfy.utils.common_upscale(img_t.movedim(-1, 1), W, H, "bilinear", "disabled").movedim(1, -1))
        pos = node_helpers.conditioning_set_values(pos, {"reference_latents": [ref_lat]}, append=True)
        neg = []
        for t_c in pos:
            d = t_c[1].copy()
            if d.get("pooled_output") is not None:
                d["pooled_output"] = torch.zeros_like(d["pooled_output"])
            neg.append([torch.zeros_like(t_c[0]), d])

        latent = torch.zeros([1, 16, 12, H // 8, W // 8], device=mm.intermediate_device())
        noise = comfy.sample.prepare_noise(latent, 42, None)
        mm.load_models_gpu([m_turbo])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        samples = comfy.sample.sample(
            m_turbo, noise, 12, 2.0, "euler", "simple",
            pos, neg, latent, denoise=1.0, disable_pbar=True, seed=42,
        )
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        batched = torch.cat([samples[:, :, i:i + 1] for i in range(samples.shape[2])], dim=0)
        dec = vae.decode(batched)
        if dec.ndim == 5 and dec.shape[1] == 1:
            dec = dec.squeeze(1)

    peak_gb = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
    free_gb = round(torch.cuda.mem_get_info()[0] / 1024 ** 3, 3)
    ref_exact = torch.load(COMFY_ROOT / "benchmarks/user_ref_compare/00_lossless_exact/stage1.pt", map_location="cpu", weights_only=True)
    ref_ss = torch.load(COMFY_ROOT / "benchmarks/user_ref_compare/05_bf16_sweetspot_11pass/stage1.pt", map_location="cpu", weights_only=True)
    m_exact = compute_metrics(ref_exact["decoded"], dec)
    m_ss = compute_metrics(ref_ss["decoded"], dec)

    print(f"NODE VERIFY [Turbo Fast (~2x)]: DiT_sample={t1 - t0:.3f}s Peak={peak_gb}GB Free={free_gb}GB", flush=True)
    print(f"  vs Exact Lossless: PSNR={m_exact['psnr_db']}dB SSIM={m_exact['ssim']} <=3u8={m_exact['u8_within3_pct']}%", flush=True)
    print(f"  vs Benchmark Ref:  PSNR={m_ss['psnr_db']}dB max_abs={m_ss['max_abs_f32']}", flush=True)
    assert m_ss["max_abs_f32"] == 0.0, f"Expected bit-exact match with benchmarked preset, got {m_ss['max_abs_f32']}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
