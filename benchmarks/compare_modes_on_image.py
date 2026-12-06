#!/usr/bin/env python3
"""
Visual + quantitative benchmark comparing exact lossless vs fast approximate modes
for Ming-Image-0.2-Design-Layer on a reference character image.
"""
from __future__ import annotations

import argparse
import json
import math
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

LAYER_NAMES = [
    "00_Composite",
    "01_Front_Hair",
    "02_Eyes_Brows",
    "03_Nose",
    "04_Mouth",
    "05_Head_Base",
    "06_Topwear",
    "07_Arms_Hands",
    "08_Bottomwear",
    "09_Legs_Shoes",
    "10_Back_Hair",
    "11_Background",
]

STAGE1_PROMPT = """Decompose this image into 11 layers with the following specifications:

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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=str, default="user_ref_tpose_buns.png")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--layers", type=int, default=11)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--cfg", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--out-root", type=str, default=r"F:\ComfyUI-MingImage\benchmarks\user_ref_compare")
    p.add_argument("--compare-ref", type=str, default=None)
    p.add_argument("--comfy-flags", type=str, default="")
    p.add_argument("--sampler", type=str, default="euler")
    p.add_argument("--scheduler", type=str, default="simple")
    p.add_argument("--fastercache-steps", type=str, default="", help="Comma-separated 0-indexed steps to reuse CFG delta (e.g. 3,5,7,9)")
    p.add_argument("--cfg1-steps", type=str, default="", help="Comma-separated 0-indexed late steps to run cond-only with cfg=1.0 (e.g. 11)")
    p.add_argument("--fbcache-thresh", type=float, default=0.0, help="If > 0, enable BF16 First-Block Residual Cache (FBCache) with relative L1 threshold")
    p.add_argument("--fbcache-start", type=int, default=3, help="First 0-indexed step eligible for FBCache skip")
    p.add_argument("--fbcache-end", type=int, default=-1, help="Last 0-indexed step eligible for FBCache skip (-1 => steps-2)")
    return p.parse_args()


def compute_metrics(ref_img, test_img):
    import numpy as np
    if ref_img.ndim == 5 and ref_img.shape[1] == 1:
        ref_img = ref_img.squeeze(1)
    if test_img.ndim == 5 and test_img.shape[1] == 1:
        test_img = test_img.squeeze(1)
    ref = ref_img.detach().cpu().float().numpy()
    tst = test_img.detach().cpu().float().numpy()
    diff = np.abs(ref - tst)
    mse = float(np.mean((ref - tst) ** 2))
    psnr = float("inf") if mse == 0.0 else float(10.0 * np.log10(1.0 / mse))
    mae = float(np.mean(diff))
    max_abs = float(np.max(diff))
    ref_u8 = np.clip(np.round(ref * 255.0), 0, 255).astype(np.uint8)
    tst_u8 = np.clip(np.round(tst * 255.0), 0, 255).astype(np.uint8)
    u8_diff = np.abs(ref_u8.astype(np.int32) - tst_u8.astype(np.int32))
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x, mu_y = float(ref.mean()), float(tst.mean())
    sig_x, sig_y = float(np.var(ref)), float(np.var(tst))
    sig_xy = float(np.mean((ref - mu_x) * (tst - mu_y)))
    ssim = float(((2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sig_x + sig_y + c2)))

    per_layer_psnr = {}
    for i in range(ref.shape[0]):
        lmse = float(np.mean((ref[i] - tst[i]) ** 2))
        lpsnr = float("inf") if lmse == 0.0 else round(float(10.0 * np.log10(1.0 / lmse)), 2)
        name = LAYER_NAMES[i] if i < len(LAYER_NAMES) else f"L{i:02d}"
        per_layer_psnr[name] = lpsnr

    return {
        "psnr_db": round(psnr, 2) if math.isfinite(psnr) else float("inf"),
        "ssim": round(ssim, 6),
        "mae_f32": round(mae, 6),
        "max_abs_f32": round(max_abs, 5),
        "u8_exact_pct": round(float(100.0 * np.mean(u8_diff == 0)), 2),
        "u8_within1_pct": round(float(100.0 * np.mean(u8_diff <= 1)), 2),
        "u8_within3_pct": round(float(100.0 * np.mean(u8_diff <= 3)), 2),
        "u8_max_diff": int(np.max(u8_diff)),
        "per_layer_psnr": per_layer_psnr,
    }


def make_sheet(layers_rgba, title_banner: str, out_path: Path):
    import numpy as np
    from PIL import Image, ImageDraw

    cols, rows = 4, 3
    tile, pad, lh, hdr = 256, 8, 22, 34

    def checker(w, h, cell=10):
        yy, xx = np.indices((h, w))
        grid = ((xx // cell) + (yy // cell)) % 2
        return Image.fromarray(np.repeat(np.where(grid[..., None] == 0, 232, 198).astype(np.uint8), 3, axis=2), "RGB")

    sheet = Image.new("RGB", (cols * (tile + pad) + pad, hdr + rows * (tile + lh + pad) + pad), (24, 26, 32))
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 10), title_banner, fill=(245, 245, 245))
    for idx, (label, im) in enumerate(layers_rgba[: cols * rows]):
        r, c = divmod(idx, cols)
        x = pad + c * (tile + pad)
        y = hdr + pad + r * (tile + lh + pad)
        chk = checker(tile, tile)
        im_s = im.resize((tile, tile), Image.LANCZOS)
        chk.paste(im_s, (0, 0), im_s)
        sheet.paste(chk, (x, y))
        draw.text((x + 4, y + tile + 3), label, fill=(235, 235, 235))
    sheet.save(out_path)


def install_fastercache_cfg(m_patch, skip_steps: set[int], cfg1_steps: set[int]):
    """Pure-BF16 CFG acceleration (ZERO new kernels, reduces GPU work):
    - On `skip_steps`: ICLR 2025 FasterCache CFG-delta reuse (skips uncond pass,
      reconstructs v_uncond = v_cond - prev_delta).
    - On `cfg1_steps`: NeurIPS 2024 Limited-Interval Guidance (skips uncond pass,
      sets v_uncond = v_cond so effective CFG = 1.0 on final fine-detail steps).
    """
    import comfy.samplers as cs

    state = {"step": 0, "prev_delta": None, "skipped_fc": 0, "skipped_cfg1": 0}

    def sampler_calc_cond_batch(args):
        model = args["model"]
        conds = args["conds"]
        x_in = args["input"]
        timestep = args["sigma"]
        model_options = args["model_options"]

        step_idx = state["step"]
        state["step"] += 1

        if len(conds) == 2 and step_idx in cfg1_steps:
            # Late-step CFG=1.0: run ONLY conds[0] and return [v_cond, v_cond]
            cond_only_out = cs.calc_cond_batch(model, [conds[0]], x_in, timestep, model_options)
            v_cond = cond_only_out[0]
            state["skipped_cfg1"] += 1
            return [v_cond, v_cond]

        if (
            len(conds) == 2
            and step_idx in skip_steps
            and state["prev_delta"] is not None
        ):
            # Run ONLY conds[0] (positive conditioning); reconstruct conds[1] (uncond) = cond - prev_delta
            cond_only_out = cs.calc_cond_batch(model, [conds[0]], x_in, timestep, model_options)
            v_cond = cond_only_out[0]
            v_uncond_est = v_cond - state["prev_delta"]
            state["skipped_fc"] += 1
            return [v_cond, v_uncond_est]

        out = cs.calc_cond_batch(model, conds, x_in, timestep, model_options)
        if len(out) == 2:
            state["prev_delta"] = (out[0] - out[1]).detach()
        return out

    m_patch.model_options["sampler_calc_cond_batch_function"] = sampler_calc_cond_batch
    return state


def install_fbcache_nextdit(m_patch, thresh: float, start_step: int, end_step: int):
    """Pure-BF16 First-Block Residual Cache (FBCache / WaveSpeed) for NextDiT.
    Uses 100% exact BF16 cuDNN SDPA kernels. Evaluates layers[0] fresh every call;
    on cache hit, skips layers[1..29] (96.7% of transformer blocks) and reuses the
    previous pass's target-token residual (layers[1..29] delta) before final_layer.
    Tracks separate caches for cond vs uncond and enforces max 1 consecutive skip.
    """
    import torch
    import comfy.ldm.common_dit
    import comfy.model_management
    import comfy.patcher_extension as pe

    stats = {
        "thresh": thresh,
        "start_step": start_step,
        "end_step": end_step,
        "total_calls": 0,
        "cache_hits": 0,
        "step_diffs": [],
    }
    cache = {}  # key -> {"prev_r0": Tensor, "prev_rem": Tensor, "last_skipped": bool, "call_idx": int}

    def fbcache_wrapper(executor, x, timesteps, context, num_tokens, attention_mask=None, **kwargs):
        self_m = executor.class_obj
        transformer_options = kwargs.get("transformer_options", {})
        cond_or_uncond = tuple(transformer_options.get("cond_or_uncond", (0,)))
        ref_latents = kwargs.get("ref_latents", [])
        ref_contexts = kwargs.get("ref_contexts", [])
        siglip_feats = kwargs.get("siglip_feats", [])
        direct_context = kwargs.get("direct_context", None)
        ref_frames = kwargs.get("ref_frames", [])

        omni = len(ref_latents) > 0
        if omni:
            return executor(x, timesteps, context, num_tokens, attention_mask, **kwargs)

        stats["total_calls"] += 1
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

        patches = transformer_options.get("patches", {})
        x_is_tensor = isinstance(x_pad, torch.Tensor)
        img, mask, img_size, cap_size, freqs_cis, timestep_zero_index = self_m.patchify_and_embed(
            x_pad, context, attention_mask, adaln_input, num_tokens,
            ref_latents=ref_latents, ref_contexts=ref_contexts, siglip_feats=siglip_feats,
            direct_context=direct_context, ref_frames=ref_frames, transformer_options=transformer_options,
        )
        freqs_cis = freqs_cis.to(img.device)

        transformer_options["total_blocks"] = len(self_m.layers)
        transformer_options["block_type"] = "double"
        pH = pW = self_m.patch_size
        t_begin = cap_size[0]
        t_end = t_begin + (frames or 1) * (img_size[0][0] // pH) * (img_size[0][1] // pW)
        can_inplace_x = (not comfy.model_management.in_training) and ("double_block" not in patches)

        # Save target-token input before layer 0 (small: ~94 MB BF16)
        pre_l0_target = img[:, t_begin:t_end].clone()

        # Run layer 0 fresh
        transformer_options["block_index"] = 0
        img = self_m.layers[0](
            img, mask, freqs_cis, adaln_input,
            timestep_zero_index=timestep_zero_index,
            transformer_options=transformer_options,
            inplace_x=can_inplace_x,
        )
        post_l0_target = img[:, t_begin:t_end].clone()
        r0 = post_l0_target - pre_l0_target
        del pre_l0_target

        entry = cache.setdefault(cond_or_uncond, {"prev_r0": None, "prev_rem": None, "last_skipped": False, "call_idx": 0})
        cidx = entry["call_idx"]
        entry["call_idx"] += 1

        rel_diff = None
        can_hit = False
        if entry["prev_r0"] is not None and entry["prev_rem"] is not None:
            num = (r0 - entry["prev_r0"]).abs().mean().item()
            den = entry["prev_r0"].abs().mean().item() + 1e-8
            rel_diff = num / den
            if (start_step <= cidx <= end_step) and (not entry["last_skipped"]) and (rel_diff < thresh):
                can_hit = True

        stats["step_diffs"].append({
            "cond_key": list(cond_or_uncond),
            "call_idx": cidx,
            "t_val": round(float(timesteps[0].item()), 4),
            "rel_l1": round(rel_diff, 5) if rel_diff is not None else None,
            "hit": can_hit,
        })

        if can_hit:
            stats["cache_hits"] += 1
            entry["last_skipped"] = True
            # Keep prev_r0 / prev_rem anchored to the last full evaluation
            img_out = post_l0_target + entry["prev_rem"]
            del post_l0_target, r0, img
            img_out = self_m.final_layer(img_out, adaln_input, timestep_zero_index=None)
            img_out = self_m.unpatchify(img_out, img_size, [0] * len(cap_size), return_tensor=x_is_tensor, frames=frames)[..., :h, :w]
            return -img_out

        # Full evaluation of layers 1..29 (with our exact last-layer dead-token pruning!)
        entry["last_skipped"] = False
        num_layers = len(self_m.layers)
        for i in range(1, num_layers - 1):
            transformer_options["block_index"] = i
            img = self_m.layers[i](
                img, mask, freqs_cis, adaln_input,
                timestep_zero_index=timestep_zero_index,
                transformer_options=transformer_options,
                inplace_x=can_inplace_x,
            )
        transformer_options["block_index"] = num_layers - 1
        img_target = self_m.layers[-1].forward_target_slice(
            img, freqs_cis, adaln_input, t_begin, t_end, transformer_options=transformer_options
        )
        del img

        entry["prev_r0"] = r0.detach()
        entry["prev_rem"] = (img_target - post_l0_target).detach()
        del post_l0_target

        img_out = self_m.final_layer(img_target, adaln_input, timestep_zero_index=None)
        img_out = self_m.unpatchify(img_out, img_size, [0] * len(cap_size), return_tensor=x_is_tensor, frames=frames)[..., :h, :w]
        return -img_out

    m_patch.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "ming_fbcache", fbcache_wrapper)
    return stats


def main():
    cli = parse_args()
    # HARD PSU SAFETY GUARD: forbid INT8 Tensor Core attention backends on this RTX 3090
    if "--use-ck-attention" in cli.comfy_flags or "--use-sage-attention" in cli.comfy_flags:
        raise RuntimeError("Blocked unsafe INT8 attention flag (--use-ck-attention / --use-sage-attention) to prevent PSU OCP trip.")
    sys.argv = ["main.py"] + cli.comfy_flags.split()
    import comfy.options
    comfy.options.enable_args_parsing()
    from comfy.cli_args import args as comfy_args, enables_dynamic_vram
    import cuda_malloc
    import comfy_aimdo.control
    if enables_dynamic_vram():
        simple_vram_headroom = None if comfy_args.reserve_vram is None else int(comfy_args.reserve_vram * 1024 ** 3)
        comfy_aimdo.control.init(simple_vram_headroom=simple_vram_headroom, nvml_pressure=not comfy_args.disable_nvml_pressure)
    if os.name == "nt":
        os.environ["MIMALLOC_PURGE_DELAY"] = "0"

    import numpy as np
    import torch
    from PIL import Image

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    import folder_paths
    import node_helpers

    out_dir = Path(cli.out_root) / cli.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Mode Benchmark [{cli.tag}] ===", flush=True)
    print(f"Steps={cli.steps} Sampler={cli.sampler}/{cli.scheduler} fastercache='{cli.fastercache_steps}' cfg1='{cli.cfg1_steps}' fbcache={cli.fbcache_thresh}", flush=True)

    dit_path = folder_paths.get_full_path_or_raise("diffusion_models", "ming_image_0.2_design_layer_yebisu_int8_bf16mix.safetensors")
    model = comfy.sd.load_diffusion_model(dit_path)
    te_path = folder_paths.get_full_path_or_raise("text_encoders", "ming_image_0.2_ling_mini_2.0_layer_yebisu_w4a8_mix.safetensors")
    clip = comfy.sd.load_clip(ckpt_paths=[te_path], embedding_directory=folder_paths.get_folder_paths("embeddings"), clip_type=comfy.sd.CLIPType.LUMINA2)
    vae_path = folder_paths.get_full_path_or_raise("vae", "ming_image_vae_bf16.safetensors")
    vae_sd, vae_meta = comfy.utils.load_torch_file(vae_path, return_metadata=True)
    vae = comfy.sd.VAE(sd=vae_sd, metadata=vae_meta)

    W, H = cli.size, cli.size
    m_patch = model.clone()
    x1, x2 = 256, 4096
    mm_slope = (1.15 - 0.5) / (x2 - x1)
    b_int = 0.5 - mm_slope * x1
    shift = (W * H / (8 * 8 * 2 * 2)) * mm_slope + b_int
    class ModelSamplingAdvanced(comfy.model_sampling.ModelSamplingFlux, comfy.model_sampling.CONST):
        pass
    model_sampling = ModelSamplingAdvanced(m_patch.model.model_config)
    model_sampling.set_parameters(shift=shift)
    m_patch.add_object_patch("model_sampling", model_sampling)

    fc_state = None
    if cli.fastercache_steps.strip() or cli.cfg1_steps.strip():
        skip_steps = {int(s.strip()) for s in cli.fastercache_steps.split(",") if s.strip()}
        cfg1_steps = {int(s.strip()) for s in cli.cfg1_steps.split(",") if s.strip()}
        fc_state = install_fastercache_cfg(m_patch, skip_steps, cfg1_steps)

    fb_stats = None
    if cli.fbcache_thresh > 0.0:
        fb_end = cli.fbcache_end if cli.fbcache_end >= 0 else (cli.steps - 2)
        fb_stats = install_fbcache_nextdit(m_patch, cli.fbcache_thresh, cli.fbcache_start, fb_end)

    im_path = COMFY_ROOT / "input" / cli.image
    pil_im = Image.open(im_path).convert("RGB").resize((W, H), Image.LANCZOS)
    img_t = torch.from_numpy(np.array(pil_im, dtype=np.float32) / 255.0).unsqueeze(0)

    with torch.no_grad():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        t_te0 = time.perf_counter()
        tokens = clip.tokenize(STAGE1_PROMPT, images=[img_t])
        pos_cond = clip.encode_from_tokens_scheduled(tokens)
        torch.cuda.synchronize()
        t_te1 = time.perf_counter()

        ref_lat = vae.encode(comfy.utils.common_upscale(img_t.movedim(-1, 1), W, H, "bilinear", "disabled").movedim(1, -1))
        pos_cond = node_helpers.conditioning_set_values(pos_cond, {"reference_latents": [ref_lat]}, append=True)
        torch.cuda.synchronize()
        t_ref1 = time.perf_counter()

        neg_cond = []
        for t_c in pos_cond:
            d = t_c[1].copy()
            if d.get("pooled_output") is not None:
                d["pooled_output"] = torch.zeros_like(d["pooled_output"])
            neg_cond.append([torch.zeros_like(t_c[0]), d])

        latent = torch.zeros([1, 16, cli.layers + 1, H // 8, W // 8], device=mm.intermediate_device())
        noise = comfy.sample.prepare_noise(latent, cli.seed, None)

        t_dit_load0 = time.perf_counter()
        mm.load_models_gpu([m_patch])
        torch.cuda.synchronize()
        t_dit0 = time.perf_counter()
        step_times = []
        last_t = [t_dit0]
        def _step_cb(step, x0, x, total_steps):
            torch.cuda.synchronize()
            now = time.perf_counter()
            step_times.append(round(now - last_t[0], 3))
            last_t[0] = now
        samples = comfy.sample.sample(
            m_patch, noise, cli.steps, cli.cfg, cli.sampler, cli.scheduler,
            pos_cond, neg_cond, latent, denoise=1.0, disable_pbar=True, seed=cli.seed,
            callback=_step_cb,
        )
        torch.cuda.synchronize()
        t_dit1 = time.perf_counter()

        t_vae0 = time.perf_counter()
        batched = torch.cat([samples[:, :, i:i+1, :, :] for i in range(samples.shape[2])], dim=0)
        decoded = vae.decode(batched)
        if decoded.ndim == 5 and decoded.shape[1] == 1:
            decoded = decoded.squeeze(1)
        elif decoded.ndim == 5:
            decoded = decoded.reshape(-1, *decoded.shape[2:])
        torch.cuda.synchronize()
        t_vae1 = time.perf_counter()

    peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    free_gb = round(torch.cuda.mem_get_info()[0] / (1024 ** 3), 3)
    print(f"[{cli.tag}] TE={t_te1-t_te0:.3f}s VAE_enc={t_ref1-t_te1:.3f}s DiT_load={t_dit0-t_dit_load0:.3f}s DiT_sample={t_dit1-t_dit0:.3f}s VAE_dec={t_vae1-t_vae0:.3f}s Total={t_vae1-t_te0:.3f}s Peak={peak_gb}GB Free={free_gb}GB | decoded={tuple(decoded.shape)}", flush=True)
    print(f"  Per-step s: {step_times}", flush=True)

    # Save reference tensors
    torch.save({"samples": samples.cpu(), "decoded": decoded.cpu()}, out_dir / "stage1.pt")

    # Save individual RGBA PNGs & restacked composite
    dec_np = np.clip(np.round(decoded.cpu().float().numpy() * 255.0), 0, 255).astype(np.uint8)
    layers_rgba = []
    for i in range(dec_np.shape[0]):
        arr = dec_np[i]
        if arr.shape[-1] == 3:
            alpha = np.full((*arr.shape[:2], 1), 255, dtype=np.uint8)
            arr = np.concatenate([arr, alpha], axis=-1)
        im = Image.fromarray(arr, "RGBA")
        name = LAYER_NAMES[i] if i < len(LAYER_NAMES) else f"L{i:02d}"
        im.save(out_dir / f"{name}.png")
        layers_rgba.append((name, im))

    restack = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for _, im in reversed(layers_rgba[1:]):
        restack.alpha_composite(im)
    restack.save(out_dir / "restacked_from_layers.png")

    metrics = None
    if cli.compare_ref:
        ref_data = torch.load(Path(cli.compare_ref) / "stage1.pt", map_location="cpu", weights_only=True)
        metrics = compute_metrics(ref_data["decoded"], decoded)
        metrics["latent_max_abs_diff"] = round(float((ref_data["samples"].float() - samples.cpu().float()).abs().max()), 5)

    res = {
        "tag": cli.tag,
        "te_s": round(t_te1 - t_te0, 3),
        "vae_enc_s": round(t_ref1 - t_te1, 3),
        "dit_load_s": round(t_dit0 - t_dit_load0, 3),
        "dit_s": round(t_dit1 - t_dit0, 3),
        "dit_total_s": round(t_dit1 - t_dit_load0, 3),
        "step_times_s": step_times,
        "vae_dec_s": round(t_vae1 - t_vae0, 3),
        "total_s": round(t_vae1 - t_te0, 3),
        "peak_alloc_gb": peak_gb,
        "free_gb": free_gb,
        "fc_state": {k: v for k, v in fc_state.items() if k != "prev_delta"} if fc_state else None,
        "fb_stats": fb_stats,
        "fidelity": metrics,
    }
    banner = f"{cli.tag} | DiT={res['dit_s']}s Total={res['total_s']}s | Peak={peak_gb}GB"
    if metrics:
        banner += f" | PSNR={metrics['psnr_db']}dB SSIM={metrics['ssim']} <=3u8={metrics['u8_within3_pct']}%"
    make_sheet(layers_rgba, banner, out_dir / "preview_sheet.png")

    with open(out_dir / "result.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"[{cli.tag}] TE={res['te_s']}s DiT={res['dit_s']}s Total={res['total_s']}s Peak={peak_gb}GB Free={free_gb}GB", flush=True)
    if metrics:
        print(f"  Fidelity: PSNR={metrics['psnr_db']}dB  SSIM={metrics['ssim']}  MAE={metrics['mae_f32']}  exact={metrics['u8_exact_pct']}%  <=3u8={metrics['u8_within3_pct']}%", flush=True)
        print(f"  Per-layer PSNR: {metrics['per_layer_psnr']}", flush=True)


if __name__ == "__main__":
    main()
