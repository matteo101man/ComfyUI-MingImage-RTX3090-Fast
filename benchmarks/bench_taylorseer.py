#!/usr/bin/env python3
"""
Apples-to-apples pure-BF16 RTX 3090 benchmark of TaylorSeer-Lite (1st & 2nd order
sigma-normalized residual extrapolation) vs existing FBCache + FasterCache presets
for Ming-Image-0.2-Design-Layer.

Safety: Pure BF16 cuDNN SDPA ONLY. Zero INT8 attention kernels.
"""
from __future__ import annotations

import json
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

import comfy.ldm.common_dit
import comfy.model_management as mm
import comfy.patcher_extension as pe
import comfy.sample
import comfy.samplers as cs
import comfy.sd
import comfy.utils
import folder_paths
import node_helpers
from benchmarks.compare_modes_on_image import LAYER_NAMES, STAGE1_PROMPT, compute_metrics, make_sheet


def patch_taylorseer(
    model,
    *,
    fastercache_steps: set[int],
    cfg1_steps: set[int],
    fb_thresh: float,
    fb_start: int,
    fb_end: int,
    max_consec_skips: int = 1,
    taylor_order: int = 1,
    taylor_alpha: float = 0.85,
    taylor_beta: float = 0.5,
    cfg_taylor_alpha: float = 0.0,
    force_skip_cond_steps: set[int] | None = None,
):
    m_patch = model.clone()
    force_skip = force_skip_cond_steps or set()

    run_state = {
        "prev_sigma": None,
        "step": 0,
        "prev_delta": None,
        "prev_delta_sigma": None,
        "delta_d1": None,
        "fb_prev_r0": None,
        "fb_last_rem": None,
        "fb_last_t": None,
        "fb_d1": None,
        "fb_d2": None,
        "fb_consec_skips": 0,
        "fb_cond_idx": 0,
        "full_passes": 0,
        "cached_passes": 0,
        "uncond_passes": 0,
    }

    def _reset_run():
        run_state["step"] = 0
        run_state["prev_delta"] = None
        run_state["prev_delta_sigma"] = None
        run_state["delta_d1"] = None
        run_state["fb_prev_r0"] = None
        run_state["fb_last_rem"] = None
        run_state["fb_last_t"] = None
        run_state["fb_d1"] = None
        run_state["fb_d2"] = None
        run_state["fb_consec_skips"] = 0
        run_state["fb_cond_idx"] = 0
        run_state["full_passes"] = 0
        run_state["cached_passes"] = 0
        run_state["uncond_passes"] = 0

    def sampler_calc_cond_batch(args):
        inner_model = args["model"]
        conds = args["conds"]
        x_in = args["input"]
        timestep = args["sigma"]
        model_options = args["model_options"]

        curr_sigma = float(timestep[0].item()) if hasattr(timestep, "numel") and timestep.numel() > 0 else float(timestep)
        if run_state["prev_sigma"] is not None and curr_sigma >= run_state["prev_sigma"] - 1e-6:
            _reset_run()
        run_state["prev_sigma"] = curr_sigma

        step_idx = run_state["step"]
        run_state["step"] += 1

        if len(conds) == 2 and step_idx in cfg1_steps:
            cond_only = cs.calc_cond_batch(inner_model, [conds[0]], x_in, timestep, model_options)
            v_cond = cond_only[0]
            return [v_cond, v_cond]

        if len(conds) == 2 and step_idx in fastercache_steps and run_state["prev_delta"] is not None:
            cond_only = cs.calc_cond_batch(inner_model, [conds[0]], x_in, timestep, model_options)
            v_cond = cond_only[0]
            delta = run_state["prev_delta"]
            if cfg_taylor_alpha > 0.0 and run_state["delta_d1"] is not None and run_state["prev_delta_sigma"] is not None:
                h = curr_sigma - run_state["prev_delta_sigma"]
                delta = delta + (cfg_taylor_alpha * h) * run_state["delta_d1"]
            return [v_cond, v_cond - delta]

        out = cs.calc_cond_batch(inner_model, conds, x_in, timestep, model_options)
        if len(out) == 2:
            run_state["uncond_passes"] += 1
            new_delta = (out[0] - out[1]).detach()
            if run_state["prev_delta"] is not None and run_state["prev_delta_sigma"] is not None:
                ds = curr_sigma - run_state["prev_delta_sigma"]
                if abs(ds) > 1e-6:
                    run_state["delta_d1"] = ((new_delta - run_state["prev_delta"]) / ds).detach()
            run_state["prev_delta"] = new_delta
            run_state["prev_delta_sigma"] = curr_sigma
        return out

    def taylorseer_wrapper(executor, x, timesteps, context, num_tokens, attention_mask=None, **kwargs):
        self_m = executor.class_obj
        transformer_options = kwargs.get("transformer_options", {})
        cond_or_uncond = tuple(transformer_options.get("cond_or_uncond", (0,)))
        ref_latents = kwargs.get("ref_latents", [])

        if (
            len(ref_latents) > 0
            or mm.in_training
            or cond_or_uncond != (0,)
            or "double_block" in transformer_options.get("patches", {})
        ):
            run_state["full_passes"] += 1
            return executor(x, timesteps, context, num_tokens, attention_mask, **kwargs)

        ref_contexts = kwargs.get("ref_contexts", [])
        siglip_feats = kwargs.get("siglip_feats", [])
        direct_context = kwargs.get("direct_context", None)
        ref_frames = kwargs.get("ref_frames", [])

        curr_t = float(timesteps[0].item()) if hasattr(timesteps, "numel") and timesteps.numel() > 0 else float(timesteps)
        t = 1.0 - timesteps
        frames = x.shape[2] if x.ndim == 5 else None
        h, w = x.shape[-2], x.shape[-1]
        x_pad = comfy.ldm.common_dit.pad_to_patch_size(
            x, (1, self_m.patch_size, self_m.patch_size) if frames else (self_m.patch_size, self_m.patch_size)
        )
        t_emb = self_m.t_embedder(t * self_m.time_scale, dtype=x_pad.dtype)
        adaln_input = t_emb
        if self_m.clip_text_pooled_proj is not None:
            pooled = kwargs.get("clip_text_pooled", None)
            if pooled is not None:
                pooled = self_m.clip_text_pooled_proj(pooled)
            else:
                pooled = torch.zeros((x_pad.shape[0], self_m.clip_text_dim), device=x_pad.device, dtype=x_pad.dtype)
            adaln_input = self_m.time_text_embed(torch.cat((t_emb, pooled), dim=-1))

        x_is_tensor = isinstance(x_pad, torch.Tensor)
        img, mask, img_size, cap_size, freqs_cis, timestep_zero_index = self_m.patchify_and_embed(
            x_pad, context, attention_mask, adaln_input, num_tokens,
            ref_latents=ref_latents, ref_contexts=ref_contexts, siglip_feats=siglip_feats,
            direct_context=direct_context, ref_frames=ref_frames, transformer_options=transformer_options,
        )
        freqs_cis = freqs_cis.to(img.device)

        if mask is not None or timestep_zero_index is not None or len(set(img_size)) != 1 or len(set(cap_size)) != 1:
            run_state["full_passes"] += 1
            return executor(x, timesteps, context, num_tokens, attention_mask, **kwargs)

        transformer_options["total_blocks"] = len(self_m.layers)
        transformer_options["block_type"] = "double"
        pH = pW = self_m.patch_size
        t_begin = cap_size[0]
        t_end = t_begin + (frames or 1) * (img_size[0][0] // pH) * (img_size[0][1] // pW)

        pre_l0_target = img[:, t_begin:t_end].clone()
        transformer_options["block_index"] = 0
        img = self_m.layers[0](
            img, mask, freqs_cis, adaln_input,
            timestep_zero_index=None,
            transformer_options=transformer_options,
            inplace_x=True,
        )
        post_l0_target = img[:, t_begin:t_end].clone()
        r0 = post_l0_target - pre_l0_target
        del pre_l0_target

        cidx = run_state["fb_cond_idx"]
        run_state["fb_cond_idx"] += 1

        can_hit = False
        if (
            run_state["fb_prev_r0"] is not None
            and run_state["fb_last_rem"] is not None
            and run_state["fb_prev_r0"].shape == r0.shape
            and (fb_start <= cidx <= fb_end)
            and (run_state["fb_consec_skips"] < max_consec_skips)
        ):
            if cidx in force_skip:
                can_hit = True
            else:
                num = (r0 - run_state["fb_prev_r0"]).abs().mean().item()
                den = run_state["fb_prev_r0"].abs().mean().item() + 1e-8
                if (num / den) < fb_thresh:
                    can_hit = True

        if can_hit:
            run_state["fb_consec_skips"] += 1
            run_state["cached_passes"] += 1
            pred_rem = run_state["fb_last_rem"]
            if taylor_order >= 1 and run_state["fb_d1"] is not None and run_state["fb_last_t"] is not None:
                dt = curr_t - run_state["fb_last_t"]
                pred_rem = pred_rem + (taylor_alpha * dt) * run_state["fb_d1"]
                if taylor_order >= 2 and run_state["fb_d2"] is not None:
                    pred_rem = pred_rem + (0.5 * taylor_beta * dt * dt) * run_state["fb_d2"]
            img_out = post_l0_target + pred_rem
            del post_l0_target, r0, img
            img_out = self_m.final_layer(img_out, adaln_input, timestep_zero_index=None)
            img_out = self_m.unpatchify(img_out, img_size, [0] * len(cap_size), return_tensor=x_is_tensor, frames=frames)[..., :h, :w]
            return -img_out

        run_state["fb_consec_skips"] = 0
        run_state["full_passes"] += 1
        num_layers = len(self_m.layers)
        for i in range(1, num_layers - 1):
            transformer_options["block_index"] = i
            img = self_m.layers[i](
                img, mask, freqs_cis, adaln_input,
                timestep_zero_index=None,
                transformer_options=transformer_options,
                inplace_x=True,
            )
        transformer_options["block_index"] = num_layers - 1
        img_target = self_m.layers[-1].forward_target_slice(
            img, freqs_cis, adaln_input, t_begin, t_end, transformer_options=transformer_options
        )
        del img

        new_rem = (img_target - post_l0_target).detach()
        if taylor_order >= 1 and run_state["fb_last_rem"] is not None and run_state["fb_last_t"] is not None:
            dt = curr_t - run_state["fb_last_t"]
            if abs(dt) > 1e-6:
                new_d1 = ((new_rem - run_state["fb_last_rem"]) / dt).detach()
                if taylor_order >= 2 and run_state["fb_d1"] is not None:
                    run_state["fb_d2"] = ((new_d1 - run_state["fb_d1"]) / dt).detach()
                run_state["fb_d1"] = new_d1

        run_state["fb_prev_r0"] = r0.detach()
        run_state["fb_last_rem"] = new_rem
        run_state["fb_last_t"] = curr_t
        del post_l0_target

        img_out = self_m.final_layer(img_target, adaln_input, timestep_zero_index=None)
        img_out = self_m.unpatchify(img_out, img_size, [0] * len(cap_size), return_tensor=x_is_tensor, frames=frames)[..., :h, :w]
        return -img_out

    m_patch.model_options["sampler_calc_cond_batch_function"] = sampler_calc_cond_batch
    m_patch.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "ming_speed_taylorseer", taylorseer_wrapper)
    return m_patch, run_state


def main() -> int:
    out_dir = COMFY_ROOT / "benchmarks" / "taylorseer_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_exact = torch.load(COMFY_ROOT / "benchmarks/user_ref_compare/00_lossless_exact/stage1.pt", map_location="cpu", weights_only=True)
    ref_dec = ref_exact["decoded"]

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
    m_base = dit.clone()
    slope = (1.15 - 0.5) / (4096 - 256)
    shift = (W * H / (8 * 8 * 2 * 2)) * slope + (0.5 - slope * 256)

    class ModelSamplingAdvanced(comfy.model_sampling.ModelSamplingFlux, comfy.model_sampling.CONST):
        pass

    ms = ModelSamplingAdvanced(m_base.model.model_config)
    ms.set_parameters(shift=shift)
    m_base.add_object_patch("model_sampling", ms)

    pil_im = Image.open(COMFY_ROOT / "input" / "user_ref_tpose_buns.png").convert("RGB").resize((W, H), Image.LANCZOS)
    img_t = torch.from_numpy(np.array(pil_im, dtype=np.float32) / 255.0).unsqueeze(0)

    with torch.no_grad():
        pos = clip.encode_from_tokens_scheduled(clip.tokenize(STAGE1_PROMPT, images=[img_t]))
        ref_lat = vae.encode(comfy.utils.common_upscale(img_t.movedim(-1, 1), W, H, "bilinear", "disabled").movedim(1, -1))
        pos = node_helpers.conditioning_set_values(pos, {"reference_latents": [ref_lat]}, append=True)
        neg = []
        for t_c in pos:
            d = t_c[1].copy()
            if d.get("pooled_output") is not None:
                d["pooled_output"] = torch.zeros_like(d["pooled_output"])
            neg.append([torch.zeros_like(t_c[0]), d])

        # Keep CLIP loaded exactly like verify_speed_node.py & standard ComfyUI runs
        # so sequential CFG matches the exact 45.82 dB benchmark environment!

        configs = [
            # 1. 9-pass pure FBCache (0th-order, 2 uncond + 7 full cond + 5 cached)
            ("07_hyper_9pass_fb_o0", dict(
                fastercache_steps={2, 3, 4, 5, 6, 7}, cfg1_steps={8, 9, 10, 11},
                fb_thresh=0.20, fb_start=3, fb_end=10, max_consec_skips=2,
                taylor_order=0, taylor_alpha=0.0, force_skip_cond_steps={3, 5, 6, 8, 9},
            )),
            # 2. 9-pass gently damped TaylorSeer (alpha=0.20)
            ("08_hyper_9pass_t1_a020", dict(
                fastercache_steps={2, 3, 4, 5, 6, 7}, cfg1_steps={8, 9, 10, 11},
                fb_thresh=0.20, fb_start=3, fb_end=10, max_consec_skips=2,
                taylor_order=1, taylor_alpha=0.20, force_skip_cond_steps={3, 5, 6, 8, 9},
            )),
            # 3. 8-pass gently damped TaylorSeer (alpha=0.20)
            ("09_ultra_8pass_t1_a020", dict(
                fastercache_steps={2, 3, 4, 5, 6, 7}, cfg1_steps={8, 9, 10, 11},
                fb_thresh=0.25, fb_start=3, fb_end=10, max_consec_skips=2,
                taylor_order=1, taylor_alpha=0.20, force_skip_cond_steps={3, 4, 6, 7, 9, 10},
            )),
            # 4. 8-pass pure FBCache with step 10 full (skip {3,4,6,7,8,9} -> polish steps 10 & 11!)
            ("10_ultra_8pass_fb_polish2", dict(
                fastercache_steps={2, 3, 4, 5, 6, 7}, cfg1_steps={8, 9, 10, 11},
                fb_thresh=0.25, fb_start=3, fb_end=9, max_consec_skips=2,
                taylor_order=0, taylor_alpha=0.0, force_skip_cond_steps={3, 4, 6, 7, 8, 9},
            )),
        ]

        results = []
        for tag, cfg in configs:
            m_run, rs = patch_taylorseer(m_base, **cfg)
            latent = torch.zeros([1, 16, 12, H // 8, W // 8], device=mm.intermediate_device())
            noise = comfy.sample.prepare_noise(latent, 42, None)
            mm.load_models_gpu([m_run])
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            samples = comfy.sample.sample(
                m_run, noise, 12, 2.0, "euler", "simple",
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
            metrics = compute_metrics(ref_dec, dec)
            worst_layer = min(metrics["per_layer_psnr"].items(), key=lambda kv: kv[1])
            row = {
                "tag": tag,
                "dit_s": round(t1 - t0, 2),
                "speedup_vs_exact_68_5s": round(68.5 / (t1 - t0), 2),
                "speedup_vs_stock_74_2s": round(74.2 / (t1 - t0), 2),
                "full_passes": rs["full_passes"],
                "cached_passes": rs["cached_passes"],
                "uncond_passes": rs["uncond_passes"],
                "peak_gb": peak_gb,
                "free_gb": free_gb,
                "psnr_db": metrics["psnr_db"],
                "ssim": metrics["ssim"],
                "u8_within3_pct": metrics["u8_within3_pct"],
                "worst_layer": f"{worst_layer[0]}={worst_layer[1]}dB",
                "per_layer_psnr": metrics["per_layer_psnr"],
            }
            results.append(row)
            print(
                f"[{tag:26s}] {row['dit_s']:5.2f}s ({row['speedup_vs_exact_68_5s']:.2f}x exact / {row['speedup_vs_stock_74_2s']:.2f}x stock) | "
                f"full={row['full_passes']} cached={row['cached_passes']} | "
                f"PSNR={row['psnr_db']:5.2f}dB SSIM={row['ssim']:.6f} <=3u8={row['u8_within3_pct']:5.2f}% | "
                f"worst={row['worst_layer']} | peak={peak_gb}GB free={free_gb}GB",
                flush=True,
            )

            # Save preview sheet for visual inspection
            layers_rgba = []
            dec_np = np.clip(np.round(dec.detach().cpu().float().numpy() * 255.0), 0, 255).astype(np.uint8)
            for li in range(dec_np.shape[0]):
                lbl = LAYER_NAMES[li] if li < len(LAYER_NAMES) else f"L{li:02d}"
                arr = dec_np[li]
                im = Image.fromarray(arr, "RGBA" if arr.shape[-1] == 4 else "RGB").convert("RGBA")
                layers_rgba.append((lbl, im))
            make_sheet(
                layers_rgba,
                f"{tag} | {row['dit_s']}s ({row['speedup_vs_exact_68_5s']}x) | PSNR {row['psnr_db']} dB | SSIM {row['ssim']}",
                out_dir / f"{tag}_sheet.png",
            )
            del m_run, samples, dec, batched
            torch.cuda.empty_cache()

        (out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("\nSaved full sweep results to", out_dir / "summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
