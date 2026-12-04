"""Paired source-latent SMS parameter scan on the ten smoke-test scenes.

The established ControlNet/SMS equations are unchanged. Each trial resets the
fake LoRA, optimizer and CPU/CUDA RNG to isolate initialization and parameters.
"""

import argparse
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler
from peft import LoraConfig
from PIL import Image, ImageDraw

from pilot import build_pipeline, load_images, use_inference_scheduler
from refine_cyberpunk import CONTROL, GUIDANCE, NEGATIVE, PROMPTS, STEPS
from sky_lock import apply_sky
from sms_smoke import decode, encode, image_tensor, predict, prompt_embeds


SCENES = (
    "city", "highway", "b33ced12-423ec0dc", "c239f9d5-ba69ae6a",
    "c9160b61-80e5089a", "b20b69d2-7767e6b6", "b35dac08-a80be8c5",
    "b5004c9e-d21fdd6e", "c13829a7-6447cab7", "c979b818-481e9da0",
)
TRIALS = (
    dict(name="baseline040_control", init="baseline", iters=40, lr=.04, lambda_dct=.0005),
    dict(name="source040_match", init="source", iters=40, lr=.04, lambda_dct=.0005),
    dict(name="source200_default", init="source", iters=200, lr=.04, lambda_dct=.0005),
    dict(name="source200_weakdct", init="source", iters=200, lr=.04, lambda_dct=.0001),
    dict(name="source200_low_lr", init="source", iters=200, lr=.01, lambda_dct=.0001),
    dict(name="source200_high_lr", init="source", iters=200, lr=.10, lambda_dct=.0001),
    dict(name="source500_weakdct", init="source", iters=500, lr=.04, lambda_dct=.0001),
)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def labelled_panel(images, labels, dest, columns=3, width=768):
    height = round(images[0].height * width / images[0].width)
    rows = (len(images) + columns - 1) // columns
    panel = Image.new("RGB", (columns * width, rows * (height + 34)), "#101820")
    draw = ImageDraw.Draw(panel)
    for index, (image, label) in enumerate(zip(images, labels)):
        x, y = (index % columns) * width, (index // columns) * (height + 34)
        panel.paste(image.resize((width, height)), (x, y + 34))
        draw.text((x + 10, y + 10), label, fill="white")
    dest.parent.mkdir(parents=True, exist_ok=True)
    panel.save(dest)


def measures(source, output):
    """Screening proxies, not an overall style-quality score."""
    src = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    dst = cv2.cvtColor(output, cv2.COLOR_RGB2GRAY)
    src_edges = cv2.Canny(src, 48, 105) > 0
    dst_edges = cv2.Canny(dst, 48, 105)
    nearby_edges = cv2.dilate(dst_edges, np.ones((5, 5), np.uint8)) > 0
    a, b = source.astype(np.float32), output.astype(np.float32)
    return dict(
        source_edge_recall_2px=float((src_edges & nearby_edges).sum() / max(1, src_edges.sum())),
        laplacian_variance=float(cv2.Laplacian(dst, cv2.CV_64F).var()),
        source_rgb_mae=float(np.abs(a - b).mean()),
    )


def control(pipe, noisy, timestep, embed, edges):
    return pipe.controlnet(noisy, timestep, encoder_hidden_states=embed,
                           controlnet_cond=edges, conditioning_scale=CONTROL, return_dict=False)


def spectrum_penalty(current, source_dct, dct_2d, low_pass, threshold, *, enabled, weight):
    # Retain a differentiable zero for module-off gradient diagnostics.
    if not enabled:
        return current.sum() * 0
    return weight * F.l1_loss(low_pass(dct_2d(current, norm="ortho"), threshold),
                              low_pass(source_dct, threshold))


def save_relevance(relevance, pixels, dest, step):
    weights = relevance.detach().float().cpu().numpy()[0, 0]
    np.save(dest / f"relevance-step{step:03}.npy", weights)
    small = np.rint(weights.clip(0, 1) * 255).astype(np.uint8)
    Image.fromarray(small).save(dest / f"relevance-step{step:03}.png")
    resized = cv2.resize(small, (pixels.shape[1], pixels.shape[0]), interpolation=cv2.INTER_LINEAR)
    color = cv2.cvtColor(cv2.applyColorMap(resized, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    overlay = np.rint(.6 * pixels.astype(np.float32) + .4 * color).clip(0, 255).astype(np.uint8)
    Image.fromarray(overlay).save(dest / f"relevance-overlay-step{step:03}.png")


def optimize(pipe, fake, schedule, dct_2d, low_pass, item, embeds, trial, dest, *, semantic_embeds=None):
    dest.mkdir(parents=True, exist_ok=True)
    src = item["src_latent"].to("cuda")
    initial = src if trial["init"] == "source" else item["base_latent"].to("cuda")
    current = torch.nn.Parameter(initial.detach().clone())
    cond, empty = embeds
    # CFG may use a negative prompt; semantic relevance still compares an edit
    # instruction against the empty prompt. Old runs retain their default path.
    ref_text_embed, ref_empty_embed = semantic_embeds if semantic_embeds is not None else embeds
    edges = image_tensor(item["edge"], centered=False).half()
    src_dct = dct_2d(src, norm="ortho").detach()
    optimizer_image = torch.optim.AdamW([current], lr=trial["lr"])
    optimizer_fake = torch.optim.AdamW([p for p in fake.parameters() if p.requires_grad], lr=1e-3)
    ordered = list(reversed(schedule.timesteps.tolist()))
    alphas, betas = schedule.alphas_cumprod.to("cuda"), schedule.betas.to("cuda")
    h, w = src.shape[-2:]
    semantic_enabled = trial.get("semantic_weight", True)
    spectrum_enabled = trial.get("spectrum_regularization", True)
    save_maps = trial.get("save_heatmaps", False)
    stop_after = min(trial.get("stop_after", trial["iters"]), trial["iters"])
    if stop_after < 1:
        raise ValueError("stop_after must be positive")
    snapshots = {1, 10, 20, 30, 40, 80, 120, 200, 300, 400, 500, stop_after}
    snapshots.update(trial.get("extra_snapshots", []))
    records = []
    started = perf_counter()
    with torch.no_grad():
        initial_image = apply_sky(item["pixels"], decode(pipe, current), item["sky"])
    Image.fromarray(initial_image).save(dest / "step000.png")
    for step in range(1, stop_after + 1):
        minimum = int(len(ordered) * .02)
        maximum = max(minimum + 1, int(len(ordered) * .5 * (1 - (step - 1) / trial["iters"])))
        index = int(torch.randint(minimum, maximum, (1,)).item())
        t = torch.tensor([ordered[index]], device="cuda", dtype=torch.long)
        previous_t = torch.tensor([ordered[index - 1]], device="cuda", dtype=torch.long)
        eps = torch.randn_like(current)
        noisy = schedule.add_noise(current.detach().half(), eps.half(), t)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            down, mid = control(pipe, noisy, t, cond, edges)
            down0, mid0 = control(pipe, noisy, t, empty, edges)
            target_cond = predict(pipe.unet, noisy, t, cond, down, mid)
            target_empty = predict(pipe.unet, noisy, t, empty, down0, mid0)
            fake_cond = predict(fake, noisy, t, cond, down, mid)
            fake_empty = predict(fake, noisy, t, empty, down0, mid0)
            target_score = target_empty + GUIDANCE * (target_cond - target_empty)
            fake_score = fake_empty + GUIDANCE * (fake_cond - fake_empty)
            alpha = alphas[t].float().view(1, 1, 1, 1)
            previous_alpha = alphas[previous_t].float().view(1, 1, 1, 1)
            sigma2 = (1 - previous_alpha) / (1 - alpha) * betas[t].float().view(1, 1, 1, 1)
            style_grad = sigma2 * (target_score - fake_score)
            if semantic_enabled or (save_maps and step in snapshots):
                noisy_src = schedule.add_noise(src.half(), eps.half(), t)
                src_down, src_mid = control(pipe, noisy_src, t, ref_text_embed, edges)
                src_down0, src_mid0 = control(pipe, noisy_src, t, ref_empty_embed, edges)
                fake.disable_adapters()
                ref_cond = predict(fake, noisy_src, t, ref_text_embed, src_down, src_mid)
                ref_empty = predict(fake, noisy_src, t, ref_empty_embed, src_down0, src_mid0)
                fake.enable_adapters()
                relevance = (ref_cond - ref_empty).mean(1, keepdim=True).abs()
                lo = relevance.amin(dim=(-2, -1), keepdim=True)
                spread = relevance.amax(dim=(-2, -1), keepdim=True) - lo
                relevance = torch.where(spread > 1e-6, (relevance - lo) / spread.clamp_min(1e-6),
                                        torch.ones_like(relevance))
                if semantic_enabled:
                    style_grad = style_grad * relevance
                if save_maps and step in snapshots:
                    save_relevance(relevance, item["pixels"], dest, step)
            style_grad = torch.nan_to_num(style_grad)
        optimizer_image.zero_grad(set_to_none=True)
        target_latent = (current.detach() - style_grad).detach()
        style_loss = .5 * F.mse_loss(current, target_latent)
        threshold = min(h + w - 2, int((int(t.item()) / 500) * (h + w - 2)))
        dct_loss = spectrum_penalty(current, src_dct, dct_2d, low_pass, threshold,
                                    enabled=spectrum_enabled, weight=trial["lambda_dct"])
        if step in snapshots:
            # Compare actual gradients: numeric loss magnitudes alone cannot tell
            # whether the content term dominates the latent update.
            content_grad = torch.autograd.grad(dct_loss, current, retain_graph=True)[0]
            content_rms = float(content_grad.square().mean().sqrt().item())
            style_rms = float(((current.detach() - target_latent) / current.numel()).square().mean().sqrt().item())
        loss = style_loss + dct_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite latent loss at step {step}")
        loss.backward()
        optimizer_image.step()

        optimizer_fake.zero_grad(set_to_none=True)
        fake_index = int(torch.randint(10, 490, (1,)).item())
        fake_t = torch.tensor([ordered[fake_index]], device="cuda", dtype=torch.long)
        fake_eps = torch.randn_like(current).half()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            noisy_fake = schedule.add_noise(current.detach().half(), fake_eps, fake_t)
            fake_down, fake_mid = control(pipe, noisy_fake, fake_t, cond, edges)
        with torch.autocast("cuda", dtype=torch.float16):
            fake_pred = predict(fake, noisy_fake, fake_t, cond, fake_down, fake_mid)
            fake_alpha = alphas[fake_t].float().view(1, 1, 1, 1)
            fake_loss = F.mse_loss(fake_alpha * fake_pred, fake_alpha * fake_eps.float())
        if not torch.isfinite(fake_loss):
            raise RuntimeError(f"Non-finite fake-LoRA loss at step {step}")
        fake_loss.backward()
        optimizer_fake.step()
        if step in snapshots:
            if not torch.isfinite(current).all():
                raise RuntimeError(f"Non-finite latent at step {step}")
            record = dict(step=step, t=int(t.item()), style_loss=float(style_loss.item()),
                          dct_loss=float(dct_loss.item()), fake_loss=float(fake_loss.item()),
                          style_grad_rms=style_rms, dct_grad_rms=content_rms,
                          elapsed_s=round(perf_counter() - started, 2))
            records.append(record)
            result = apply_sky(item["pixels"], decode(pipe, current.detach()), item["sky"])
            Image.fromarray(result).save(dest / f"step{step:03}.png")
            write_json(dest / "progress.json", dict(trial=trial, records=records))
            print("SMS", item["scene"], trial["name"], record, flush=True)
    final_pixels = apply_sky(item["pixels"], decode(pipe, current.detach()), item["sky"])
    final = Image.fromarray(final_pixels)
    final.save(dest / "final.png")
    torch.save(current.detach().cpu(), dest / "final_latent.pt")
    result = dict(scene=item["scene"], trial=trial, seconds=round(perf_counter() - started, 2),
                  planned_iterations=trial["iters"], completed_iterations=stop_after,
                  sky_locked=bool(item["sky"].any()), metrics=measures(item["pixels"], final_pixels),
                  records=records)
    write_json(dest / "settings.json", result)
    return final, result


def validate_inputs(root, upstream, scenes):
    for scene in scenes:
        source, edge = load_images(root / "prepared/holdout" / scene)
        if source.size != edge.size or source.width % 8 or source.height % 8:
            raise ValueError(f"Invalid image dimensions: {scene}")
    files = [root / "models/canny/diffusion_pytorch_model.safetensors",
             root / "models/sd15/unet/diffusion_pytorch_model.safetensors",
             root / "models/sd15/vae/diffusion_pytorch_model.safetensors",
             root / "models/sd15/text_encoder/model.safetensors",
             root / "remote-results/checkpoints/cyberpunk/r4/step180/pytorch_lora_weights.safetensors",
             upstream / "dct_util.py"]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)


def validate_equations(root, dct_2d, low_pass):
    schedule = DDIMScheduler.from_pretrained(root / "models/sd15", subfolder="scheduler", local_files_only=True)
    schedule.set_timesteps(500)
    assert schedule.config.prediction_type == "epsilon"
    ordered = list(reversed(schedule.timesteps.tolist()))
    for trial in TRIALS:
        for step in (1, trial["iters"]):
            minimum = int(len(ordered) * .02)
            maximum = max(minimum + 1, int(len(ordered) * .5 * (1 - (step - 1) / trial["iters"])))
            for index in (minimum, maximum - 1):
                t, previous = ordered[index], ordered[index - 1]
                a, ap = schedule.alphas_cumprod[t], schedule.alphas_cumprod[previous]
                variance = (1 - ap) / (1 - a) * schedule.betas[t]
                assert torch.isfinite(variance) and variance > 0
                assert 0 <= int(t / 500 * (54 + 96 - 2)) <= 54 + 96 - 2
    # The source initialization has zero content penalty; it is free to receive
    # a style update. A subsequent content difference produces finite gradients.
    source = torch.linspace(-1, 1, 4 * 6 * 8).reshape(1, 4, 6, 8)
    x = source.clone().requires_grad_(True)
    spectrum_source = low_pass(dct_2d(source, norm="ortho"), 5)
    zero_penalty = F.l1_loss(low_pass(dct_2d(x, norm="ortho"), 5), spectrum_source)
    assert zero_penalty.item() == 0
    x = (source + .1).requires_grad_(True)
    penalty = .0005 * F.l1_loss(low_pass(dct_2d(x, norm="ortho"), 5), spectrum_source)
    gradient = torch.autograd.grad(penalty, x)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    print("EQUATIONS PASS: timestep ranges, variance, source initialization, rectangular DCT backward", flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--sms-upstream", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=348)
    cli.add_argument("--preflight-only", action="store_true")
    args = cli.parse_args()
    validate_inputs(args.root, args.sms_upstream, SCENES)
    sys.path.insert(0, str(args.sms_upstream))
    from dct_util import dct_2d, low_pass

    validate_equations(args.root, dct_2d, low_pass)
    if args.preflight_only:
        print("PREFLIGHT PASS", len(SCENES), "scenes", len(TRIALS), "trials", flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    print("CUDA", torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda, flush=True)
    started = perf_counter()
    pipe = build_pipeline(args.root, reference=False, offload=False)
    use_inference_scheduler(pipe)
    fake = copy.deepcopy(pipe.unet)
    fake.requires_grad_(False)
    fake.add_adapter(LoraConfig(r=8, lora_alpha=32, init_lora_weights="gaussian", target_modules=["to_q", "to_v"]))
    for name, p in fake.named_parameters():
        if p.requires_grad:
            if "lora_" not in name:
                raise RuntimeError(f"Unexpected trainable parameter: {name}")
            p.data = p.data.float()
    fake.train()
    initial_fake = {n: p.detach().clone() for n, p in fake.named_parameters() if p.requires_grad}
    pipe.load_lora_weights(args.root / "remote-results/checkpoints/cyberpunk/r4/step180",
                           weight_name="pytorch_lora_weights.safetensors", adapter_name="target", local_files_only=True)
    pipe.set_adapters("target", adapter_weights=.62)
    for model in (pipe.unet, pipe.vae, pipe.controlnet, pipe.text_encoder):
        model.requires_grad_(False)
        model.eval()
    schedule = DDIMScheduler.from_pretrained(args.root / "models/sd15", subfolder="scheduler", local_files_only=True)
    schedule.set_timesteps(500)
    embeds = (prompt_embeds(pipe, PROMPTS["blue-amber"]), prompt_embeds(pipe, ""))
    config = dict(scenes=list(SCENES), trials=list(TRIALS), seed=args.seed,
                  previous_run="sms-smoke-1099206", lora="cyberpunk/r4/step180", lora_weight=.62,
                  controlnet=CONTROL, guidance=GUIDANCE, baseline_steps=STEPS, baseline_strength=.75,
                  baseline_scheduler="DPM-Solver multistep/Karras", sms_scheduler="DDIM/500",
                  image_optimizer="AdamW/constant lr", fake_lr=.001, fake_rank=8, fake_alpha=32,
                  paired_rng=True, semantic_prompt=PROMPTS["blue-amber"],
                  metric_note="Edge recall, sharpness, and RGB change are proxies; style needs image inspection.",
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_json(args.out / "settings.json", config)
    code_dest = args.out / "code"
    code_dest.mkdir(exist_ok=True)
    for filename in ("sms_source_scan.py", "sms_smoke.py", "pilot.py", "refine_cyberpunk.py", "sky_lock.py", "pairing.py"):
        shutil.copy2(Path(__file__).parent / filename, code_dest / filename)
    items = []
    for scene in SCENES:
        source, edge = load_images(args.root / "prepared/holdout" / scene)
        mask_path = args.root.parent / "assets/sky" / f"{scene}-sky-mask.png"
        if mask_path.exists():
            with Image.open(mask_path) as mask:
                sky = np.asarray(mask.convert("L")) >= 128
        else:
            sky = np.zeros((source.height, source.width), bool)
        pixels = np.asarray(source)
        with torch.inference_mode():
            base = pipe(prompt=PROMPTS["blue-amber"], negative_prompt=NEGATIVE, image=source, control_image=edge,
                        width=source.width, height=source.height, strength=.75,
                        controlnet_conditioning_scale=CONTROL, num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                        generator=torch.Generator("cpu").manual_seed(args.seed)).images[0].convert("RGB")
        inputs = args.out / "inputs" / scene
        inputs.mkdir(parents=True, exist_ok=True)
        source.save(inputs / "original.png")
        edge.save(inputs / "canny.png")
        base.save(inputs / "baseline-raw.png")
        baseline = Image.fromarray(apply_sky(pixels, np.asarray(base), sky))
        baseline.save(inputs / "baseline.png")
        items.append(dict(scene=scene, source=source, edge=edge, pixels=pixels, sky=sky, baseline=baseline,
                          src_latent=encode(pipe, source).detach().cpu(),
                          base_latent=encode(pipe, base).detach().cpu()))
    # A separate deterministic stream per image, reset for every parameter group.
    results = []
    for trial in TRIALS:
        for scene_index, item in enumerate(items):
            with torch.no_grad():
                for name, p in fake.named_parameters():
                    if p.requires_grad:
                        p.copy_(initial_fake[name])
            torch.manual_seed(args.seed + scene_index)
            dest = args.out / trial["name"] / item["scene"]
            final, record = optimize(pipe, fake, schedule, dct_2d, low_pass, item, embeds, trial, dest)
            results.append(record)
            labelled_panel([item["source"], item["baseline"], final],
                           ["Original", "LoRA + Canny", trial["name"]],
                           args.out / "comparisons" / trial["name"] / f"{item['scene']}.png")
            # Rebuild each scene's compact grid as soon as a new trial finishes.
            grid_images, labels = [item["source"], item["baseline"]], ["Original", "LoRA + Canny"]
            for completed in TRIALS:
                path = args.out / completed["name"] / item["scene"] / "final.png"
                if path.exists():
                    with Image.open(path) as image:
                        grid_images.append(image.convert("RGB"))
                    labels.append(completed["name"])
            labelled_panel(grid_images, labels, args.out / "grids" / f"{item['scene']}.jpg", width=512)
            write_json(args.out / "progress.json", dict(completed=len(results), total=len(TRIALS) * len(items),
                                                        results=results, elapsed_s=round(perf_counter() - started, 2)))
    config.update(completed=len(results), seconds=round(perf_counter() - started, 2),
                  cuda_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
    write_json(args.out / "settings.json", config)
    print("PASS", len(results), "trials", config["seconds"], "seconds", args.out, flush=True)


if __name__ == "__main__":
    main()
