"""Small cyberpunk SMS engineering check; not a paper reproduction benchmark."""

import argparse
import copy
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler
from peft import LoraConfig
from PIL import Image, ImageDraw

from pilot import build_pipeline, load_images, use_inference_scheduler
from refine_cyberpunk import CONTROL, GUIDANCE, NEGATIVE, PROMPTS, STEPS
from sky_lock import apply_sky


def image_tensor(image, centered=True):
    x = torch.from_numpy(np.asarray(image, dtype=np.float32).copy()).permute(2, 0, 1)[None].to("cuda") / 255
    return x * 2 - 1 if centered else x


def encode(pipe, image):
    with torch.no_grad():
        return (pipe.vae.encode(image_tensor(image).half()).latent_dist.mode() * pipe.vae.config.scaling_factor).float()


def decode(pipe, latent):
    with torch.no_grad():
        x = pipe.vae.decode((latent / pipe.vae.config.scaling_factor).half()).sample.float()
    x = ((x[0] / 2 + .5).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    return x


def prompt_embeds(pipe, prompt):
    ids = pipe.tokenizer(prompt, padding="max_length", max_length=pipe.tokenizer.model_max_length,
                         truncation=True, return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        return pipe.text_encoder(ids)[0]


def predict(unet, noisy, timestep, embed, down, mid):
    return unet(noisy, timestep, encoder_hidden_states=embed,
                down_block_additional_residuals=down,
                mid_block_additional_residual=mid).sample.float()


def save_triptych(source, baseline, sms, dest):
    width, height = source.size
    panel = Image.new("RGB", (width * 3, height + 32), "#101820")
    draw = ImageDraw.Draw(panel)
    for index, (label, image) in enumerate((("Original", source), ("LoRA + Canny", baseline), ("LoRA + Canny + SMS", sms))):
        panel.paste(image, (index * width, 32))
        draw.text((index * width + 12, 10), label, fill="white")
    dest.parent.mkdir(parents=True, exist_ok=True)
    panel.save(dest)


def run_scene(pipe, fake, noise_schedule, dct_2d, low_pass, root, out, scene, iters, lr, seed):
    source, edge = load_images(root / "prepared/holdout" / scene)
    sky_path = root.parent / "assets/sky" / f"{scene}-sky-mask.png"
    if sky_path.exists():
        with Image.open(sky_path) as mask:
            sky = np.asarray(mask.convert("L")) >= 128
    else:
        sky = np.zeros((source.height, source.width), dtype=bool)
    src_pixels = np.asarray(source)
    dest = out / scene
    dest.mkdir(parents=True, exist_ok=True)
    source.save(dest / "original.png")
    prompt = PROMPTS["blue-amber"]
    pipe.set_adapters("target", adapter_weights=.62)
    t0 = perf_counter()
    with torch.inference_mode():
        baseline = pipe(prompt=prompt, negative_prompt=NEGATIVE, image=source, control_image=edge,
                        width=source.width, height=source.height, strength=.75,
                        controlnet_conditioning_scale=CONTROL, num_inference_steps=STEPS,
                        guidance_scale=GUIDANCE,
                        generator=torch.Generator("cpu").manual_seed(seed)).images[0].convert("RGB")
    baseline_seconds = perf_counter() - t0
    baseline_image = Image.fromarray(apply_sky(src_pixels, np.asarray(baseline), sky))
    baseline_image.save(dest / "m1-lora-canny.png")
    print(f"BASELINE {scene} {baseline_seconds:.1f}s", flush=True)

    src_latent = encode(pipe, source).detach()
    current = torch.nn.Parameter(encode(pipe, baseline).detach())
    cond = prompt_embeds(pipe, prompt)
    uncond = prompt_embeds(pipe, "")
    edge_tensor = image_tensor(edge, centered=False).half()
    src_dct = dct_2d(src_latent, norm="ortho").detach()
    optimizer_image = torch.optim.AdamW([current], lr=lr)
    fake_params = [p for p in fake.parameters() if p.requires_grad]
    optimizer_fake = torch.optim.AdamW(fake_params, lr=1e-3)
    h, w = src_latent.shape[-2:]
    log = []
    started = perf_counter()
    ordered_timesteps = list(reversed(noise_schedule.timesteps.tolist()))
    alpha_cumprod_gpu = noise_schedule.alphas_cumprod.to("cuda")
    betas_gpu = noise_schedule.betas.to("cuda")
    for step in range(1, iters + 1):
        # Both branches see exactly the same noisy current latent and Canny residuals.
        min_step = int(len(ordered_timesteps) * .02)
        max_step = max(min_step + 1, int(len(ordered_timesteps) * .5 * (1 - (step - 1) / iters)))
        index = int(torch.randint(min_step, max_step, (1,)).item())
        t = torch.tensor([ordered_timesteps[index]], device="cuda", dtype=torch.long)
        t_prev = torch.tensor([ordered_timesteps[index - 1]], device="cuda", dtype=torch.long)
        eps = torch.randn_like(current)
        noisy = noise_schedule.add_noise(current.detach().half(), eps.half(), t)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            down, mid = pipe.controlnet(noisy, t, encoder_hidden_states=cond,
                                        controlnet_cond=edge_tensor, conditioning_scale=CONTROL,
                                        return_dict=False)
            down_neg, mid_neg = pipe.controlnet(noisy, t, encoder_hidden_states=uncond,
                                                controlnet_cond=edge_tensor, conditioning_scale=CONTROL,
                                                return_dict=False)
            target_cond = predict(pipe.unet, noisy, t, cond, down, mid)
            target_uncond = predict(pipe.unet, noisy, t, uncond, down_neg, mid_neg)
            fake_cond = predict(fake, noisy, t, cond, down, mid)
            fake_uncond = predict(fake, noisy, t, uncond, down_neg, mid_neg)
            target_score = target_uncond + GUIDANCE * (target_cond - target_uncond)
            fake_score = fake_uncond + GUIDANCE * (fake_cond - fake_uncond)
            alpha = alpha_cumprod_gpu[t].float().view(1, 1, 1, 1)
            alpha_prev = alpha_cumprod_gpu[t_prev].float().view(1, 1, 1, 1)
            beta = betas_gpu[t].float().view(1, 1, 1, 1)
            sigma2 = ((1 - alpha_prev) / (1 - alpha)) * beta
            style_grad = sigma2 * (target_score - fake_score)

            # Semantic relevance: prompt-conditioned versus empty-prompt prediction
            # on a noisy version of the original, with the fake adapter disabled.
            noisy_src = noise_schedule.add_noise(src_latent.half(), eps.half(), t)
            src_down, src_mid = pipe.controlnet(noisy_src, t, encoder_hidden_states=cond,
                                                  controlnet_cond=edge_tensor,
                                                  conditioning_scale=CONTROL, return_dict=False)
            src_down0, src_mid0 = pipe.controlnet(noisy_src, t, encoder_hidden_states=uncond,
                                                    controlnet_cond=edge_tensor,
                                                    conditioning_scale=CONTROL, return_dict=False)
            fake.disable_adapters()
            ref_cond = predict(fake, noisy_src, t, cond, src_down, src_mid)
            ref_empty = predict(fake, noisy_src, t, uncond, src_down0, src_mid0)
            fake.enable_adapters()
            relevance = (ref_cond - ref_empty).mean(dim=1, keepdim=True).abs()
            minimum = relevance.amin(dim=(-2, -1), keepdim=True)
            spread = relevance.amax(dim=(-2, -1), keepdim=True) - minimum
            relevance = torch.where(spread > 1e-6, (relevance - minimum) / spread.clamp_min(1e-6),
                                    torch.ones_like(relevance))
            style_grad = torch.nan_to_num(style_grad * relevance)

        # SMS surrogate gradient plus progressive low-frequency source constraint.
        optimizer_image.zero_grad(set_to_none=True)
        target_latent = (current.detach() - style_grad).detach()
        style_loss = .5 * F.mse_loss(current, target_latent)
        threshold = min(h + w - 2, int((int(t.item()) / 500) * (h + w - 2)))
        spectrum = low_pass(dct_2d(current, norm="ortho"), threshold)
        source_spectrum = low_pass(src_dct, threshold)
        dct_loss = .0005 * F.l1_loss(spectrum, source_spectrum)
        (style_loss + dct_loss).backward()
        optimizer_image.step()

        # Current-result LoRA tracks the updated image, as in SMS.
        optimizer_fake.zero_grad(set_to_none=True)
        t_fake = torch.tensor([ordered_timesteps[int(torch.randint(10, 490, (1,)).item())]],
                              device="cuda", dtype=torch.long)
        eps_fake = torch.randn_like(current).half()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            noisy_fake = noise_schedule.add_noise(current.detach().half(), eps_fake, t_fake)
            down_fake, mid_fake = pipe.controlnet(noisy_fake, t_fake, encoder_hidden_states=cond,
                                                  controlnet_cond=edge_tensor,
                                                  conditioning_scale=CONTROL, return_dict=False)
        with torch.autocast("cuda", dtype=torch.float16):
            pred_fake = predict(fake, noisy_fake, t_fake, cond, down_fake, mid_fake)
            alpha_fake = alpha_cumprod_gpu[t_fake].float().view(1, 1, 1, 1)
            fake_loss = F.mse_loss(alpha_fake * pred_fake, alpha_fake * eps_fake.float())
        fake_loss.backward()
        optimizer_fake.step()
        if step == 1 or step % 10 == 0 or step == iters:
            record = dict(step=step, style_loss=float(style_loss.item()), dct_loss=float(dct_loss.item()),
                          fake_loss=float(fake_loss.item()), elapsed_s=round(perf_counter() - started, 1))
            log.append(record)
            result = apply_sky(src_pixels, decode(pipe, current.detach()), sky)
            Image.fromarray(result).save(dest / f"sms-step{step:03}.png")
            print(f"SMS {scene} {record}", flush=True)
    sms_image = Image.fromarray(apply_sky(src_pixels, decode(pipe, current.detach()), sky))
    sms_image.save(dest / "m3-sms.png")
    save_triptych(source, baseline_image, sms_image, out / "comparisons" / f"{scene}.png")
    return dict(scene=scene, baseline_s=round(baseline_seconds, 2), sms_s=round(perf_counter() - started, 2),
                iterations=iters, sky_locked=bool(sky.any()), records=log)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--sms-upstream", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--scene", action="append")
    cli.add_argument("--iters", type=int, default=40)
    cli.add_argument("--lr", type=float, default=.04)
    cli.add_argument("--seed", type=int, default=348)
    args = cli.parse_args()
    sys.path.insert(0, str(args.sms_upstream))
    from dct_util import dct_2d, low_pass

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    print("CUDA", torch.cuda.get_device_name(0), torch.version.cuda, flush=True)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    pipe = build_pipeline(args.root, reference=False, offload=False)
    use_inference_scheduler(pipe)
    fake = copy.deepcopy(pipe.unet)
    for p in fake.parameters():
        p.requires_grad_(False)
    fake.add_adapter(LoraConfig(r=8, lora_alpha=32, init_lora_weights="gaussian",
                                target_modules=["to_q", "to_v"]))
    for name, p in fake.named_parameters():
        if p.requires_grad:
            if "lora_" not in name:
                raise RuntimeError(f"Unexpected trainable fake weight: {name}")
            p.data = p.data.float()
    fake.train()
    pipe.load_lora_weights(args.root / "remote-results/checkpoints/cyberpunk/r4/step180",
                           weight_name="pytorch_lora_weights.safetensors", adapter_name="target",
                           local_files_only=True)
    pipe.unet.eval()
    for p in pipe.unet.parameters():
        p.requires_grad_(False)
    noise_schedule = DDIMScheduler.from_pretrained(args.root / "models/sd15", subfolder="scheduler",
                                                   local_files_only=True)
    noise_schedule.set_timesteps(500)
    args.out.mkdir(parents=True, exist_ok=True)
    scenes = list(args.scene or ("city", "highway"))
    manifest_path = args.root / "prepared/holdout/sms_smoke_manifest.json"
    if manifest_path.exists():
        prepared = json.loads(manifest_path.read_text())
        scenes.extend(item["scene"] for item in prepared)
    scenes = list(dict.fromkeys(scenes))
    print("SCENES", len(scenes), scenes, flush=True)
    results = []
    initial_fake_lora = {name: p.detach().clone() for name, p in fake.named_parameters() if p.requires_grad}
    for scene in scenes:
        if not scene.replace("-", "").replace("_", "").isalnum():
            raise ValueError(f"Invalid scene name: {scene}")
        for name, p in fake.named_parameters():
            if p.requires_grad:
                p.data.copy_(initial_fake_lora[name])
        results.append(run_scene(pipe, fake, noise_schedule, dct_2d, low_pass, args.root, args.out,
                                 scene, args.iters, args.lr, args.seed))
    (args.out / "settings.json").write_text(json.dumps(dict(
        scenes=results, lora="cyberpunk/r4/step180", lora_weight=.62,
        controlnet=CONTROL, guidance=GUIDANCE, baseline_steps=STEPS,
        sms_iters=args.iters, sms_lr=args.lr, lambda_dct=.0005,
        sms_scheduler="DDIM/500", fake_lora_rank=8, fake_lora_alpha=32,
        seed=args.seed, cuda_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
        note="Engineering smoke test: initialized SMS at M1 latent; project LoRA and Canny in both branches."
    ), indent=2) + "\n")
    print("PASS", args.out, flush=True)


if __name__ == "__main__":
    main()
