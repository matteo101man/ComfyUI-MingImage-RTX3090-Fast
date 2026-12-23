"""
Ming-Image Speed Presets for ComfyUI (Pure BF16, Zero INT8 Attention).

Provides four user-friendly presets on top of the permanent bit-exact lossless
Ming-Image-0.2-Design-Layer optimizations:

  1. Exact (Lossless)             -- Bit-exact (PSNR = inf, SSIM = 1.0). No approximation.
  2. Balanced Fast (~1.5x)        -- Pure BF16 FBCache + FasterCache + late CFG=1.0
                                     (49.15 dB PSNR, 0.99994 SSIM, 15 full passes + 4 cached).
  3. Turbo Fast (~2x)             -- Pure BF16 FBCache + FasterCache + late CFG=1.0 with
                                     exact early steps 0-1 and full 30-layer final polish
                                     (45.82 dB PSNR, 0.99987 SSIM, 11 full passes + 4 cached).
  4. Ultra Fast TaylorSeer (~3.7x)-- Pure BF16 damped 1st-order TaylorSeer-Lite (alpha=0.20)
                                     + FasterCache + late CFG=1.0 (18.41s vs 68.5s exact /
                                     74.2s stock, 41.12 dB PSNR, 0.99963 SSIM, 8 full + 6
                                     forecasted passes, +1.13 dB over 0th-order FBCache).

All presets use standard BF16 cuDNN SDPA and reduce total GPU compute rather than
invoking high-current INT8 Tensor Core attention kernels.
"""

from __future__ import annotations

import torch
import comfy.ldm.common_dit
import comfy.model_management
import comfy.patcher_extension as pe
import comfy.samplers as cs


PRESET_EXACT = "Exact (Lossless)"
PRESET_BALANCED = "Balanced Fast (~1.5x)"
PRESET_TURBO = "Turbo Fast (~2x)"
PRESET_ULTRA_TAYLOR = "Ultra Fast TaylorSeer (~3.7x)"

PRESET_CHOICES = [
    PRESET_EXACT,
    PRESET_BALANCED,
    PRESET_TURBO,
    PRESET_ULTRA_TAYLOR,
]

PRESET_ALIASES = {
    "exact": PRESET_EXACT,
    "lossless": PRESET_EXACT,
    "balanced": PRESET_BALANCED,
    "fast": PRESET_BALANCED,
    "turbo": PRESET_TURBO,
    "ultra": PRESET_ULTRA_TAYLOR,
    "taylor": PRESET_ULTRA_TAYLOR,
    "taylorseer": PRESET_ULTRA_TAYLOR,
}

# Verified 12-step pure-BF16 schedules (RTX 3090, Ming-Image-0.2-Design-Layer)
_PRESET_CONFIGS = {
    PRESET_BALANCED: {
        "fastercache_steps": {3, 5, 7, 9},
        "cfg1_steps": {11},
        "fbcache_thresh": 0.14,
        "fbcache_start": 3,
        "fbcache_end": 10,
        "max_consec_skips": 1,
        "taylor_order": 0,
        "taylor_alpha": 0.0,
        "force_skip_cond_steps": set(),
    },
    PRESET_TURBO: {
        "fastercache_steps": {2, 3, 5, 6, 7},
        "cfg1_steps": {8, 9, 10, 11},
        "fbcache_thresh": 0.14,
        "fbcache_start": 3,
        "fbcache_end": 10,
        "max_consec_skips": 1,
        "taylor_order": 0,
        "taylor_alpha": 0.0,
        "force_skip_cond_steps": set(),
    },
    PRESET_ULTRA_TAYLOR: {
        "fastercache_steps": {2, 3, 4, 5, 6, 7},
        "cfg1_steps": {8, 9, 10, 11},
        "fbcache_thresh": 0.25,
        "fbcache_start": 3,
        "fbcache_end": 10,
        "max_consec_skips": 2,
        "taylor_order": 1,
        "taylor_alpha": 0.20,
        "force_skip_cond_steps": {3, 4, 6, 7, 9, 10},
    },
}


def normalize_preset_name(preset: str) -> str:
    if preset in PRESET_CHOICES:
        return preset
    key = preset.strip().lower()
    if key in PRESET_ALIASES:
        return PRESET_ALIASES[key]
    raise ValueError(f"Unknown Ming-Image speed preset: {preset!r}. Expected one of {PRESET_CHOICES}.")


def apply_ming_speed_preset(model, preset: str):
    """Clone `model` and attach pure-BF16 FBCache / TaylorSeer-Lite + FasterCache + late CFG=1.0 hooks."""
    canonical = normalize_preset_name(preset)
    if canonical == PRESET_EXACT:
        return model

    cfg = _PRESET_CONFIGS[canonical]
    skip_steps = cfg["fastercache_steps"]
    cfg1_steps = cfg["cfg1_steps"]
    fb_thresh = cfg["fbcache_thresh"]
    fb_start = cfg["fbcache_start"]
    fb_end = cfg["fbcache_end"]
    max_consec_skips = cfg["max_consec_skips"]
    taylor_order = cfg["taylor_order"]
    taylor_alpha = cfg["taylor_alpha"]
    force_skip_cond = cfg["force_skip_cond_steps"]

    m_patch = model.clone()

    # Shared per-run state; automatically resets whenever a new sampling run starts
    # (detected when sigma increases or resets to a higher noise level).
    run_state = {
        "prev_sigma": None,
        "step": 0,
        "prev_delta": None,
        "fb_prev_r0": None,
        "fb_prev_rem": None,
        "fb_last_t": None,
        "fb_d1": None,
        "fb_consec_skips": 0,
        "fb_cond_idx": 0,
    }

    def _reset_run():
        run_state["step"] = 0
        run_state["prev_delta"] = None
        run_state["fb_prev_r0"] = None
        run_state["fb_prev_rem"] = None
        run_state["fb_last_t"] = None
        run_state["fb_d1"] = None
        run_state["fb_consec_skips"] = 0
        run_state["fb_cond_idx"] = 0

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

        if len(conds) == 2 and step_idx in skip_steps and run_state["prev_delta"] is not None:
            cond_only = cs.calc_cond_batch(inner_model, [conds[0]], x_in, timestep, model_options)
            v_cond = cond_only[0]
            return [v_cond, v_cond - run_state["prev_delta"]]

        out = cs.calc_cond_batch(inner_model, conds, x_in, timestep, model_options)
        if len(out) == 2:
            run_state["prev_delta"] = (out[0] - out[1]).detach()
        return out

    def fbcache_wrapper(executor, x, timesteps, context, num_tokens, attention_mask=None, **kwargs):
        self_m = executor.class_obj
        transformer_options = kwargs.get("transformer_options", {})
        cond_or_uncond = tuple(transformer_options.get("cond_or_uncond", (0,)))
        ref_latents = kwargs.get("ref_latents", [])

        # Fall back to exact path for omni mode, training, or uncond passes (keeps VRAM low)
        if (
            len(ref_latents) > 0
            or comfy.model_management.in_training
            or cond_or_uncond != (0,)
            or "double_block" in transformer_options.get("patches", {})
        ):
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
            and run_state["fb_prev_rem"] is not None
            and run_state["fb_prev_r0"].shape == r0.shape
            and (fb_start <= cidx <= fb_end)
            and (run_state["fb_consec_skips"] < max_consec_skips)
        ):
            if cidx in force_skip_cond:
                can_hit = True
            else:
                num = (r0 - run_state["fb_prev_r0"]).abs().mean().item()
                den = run_state["fb_prev_r0"].abs().mean().item() + 1e-8
                if (num / den) < fb_thresh:
                    can_hit = True

        if can_hit:
            run_state["fb_consec_skips"] += 1
            pred_rem = run_state["fb_prev_rem"]
            if taylor_order >= 1 and taylor_alpha > 0.0 and run_state["fb_d1"] is not None and run_state["fb_last_t"] is not None:
                dt = curr_t - run_state["fb_last_t"]
                pred_rem = pred_rem + (taylor_alpha * dt) * run_state["fb_d1"]
            img_out = post_l0_target + pred_rem
            del post_l0_target, r0, img
            img_out = self_m.final_layer(img_out, adaln_input, timestep_zero_index=None)
            img_out = self_m.unpatchify(img_out, img_size, [0] * len(cap_size), return_tensor=x_is_tensor, frames=frames)[..., :h, :w]
            return -img_out

        run_state["fb_consec_skips"] = 0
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
        if taylor_order >= 1 and run_state["fb_prev_rem"] is not None and run_state["fb_last_t"] is not None:
            dt = curr_t - run_state["fb_last_t"]
            if abs(dt) > 1e-6:
                run_state["fb_d1"] = ((new_rem - run_state["fb_prev_rem"]) / dt).detach()

        run_state["fb_prev_r0"] = r0.detach()
        run_state["fb_prev_rem"] = new_rem
        run_state["fb_last_t"] = curr_t
        del post_l0_target

        img_out = self_m.final_layer(img_target, adaln_input, timestep_zero_index=None)
        img_out = self_m.unpatchify(img_out, img_size, [0] * len(cap_size), return_tensor=x_is_tensor, frames=frames)[..., :h, :w]
        return -img_out

    m_patch.model_options["sampler_calc_cond_batch_function"] = sampler_calc_cond_batch
    m_patch.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "ming_speed_fbcache", fbcache_wrapper)
    return m_patch


class MingImageSpeedPreset:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "preset": (PRESET_CHOICES, {"default": PRESET_EXACT}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = "Ming-Image/Acceleration"

    def apply(self, model, preset):
        return (apply_ming_speed_preset(model, preset),)


NODE_CLASS_MAPPINGS = {
    "MingImageSpeedPreset": MingImageSpeedPreset,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MingImageSpeedPreset": "Ming-Image Speed Preset",
}
