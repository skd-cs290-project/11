import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import ControlNetModel, DDPMScheduler, DPMSolverMultistepScheduler, StableDiffusionControlNetImg2ImgPipeline
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from PIL import Image
from safetensors.torch import load_file

from pairing import split_inputs


STYLES = {
    "watercolor": "transparent watercolor painting, dispersed cobalt and ochre pigment washes, visible warm cotton paper, ink and wash linework",
    "cyberpunk": "cyberpunk concept painting, electric cyan and cobalt neon on surfaces, warm copper lights, vivid violet shadows, futuristic metallic materials",
}
PRESERVATION = "original forward dashcam view, fixed lane layout, existing car silhouettes and roadside sign panels"
NEGATIVE = "different viewpoint, warped road, new cars, pedestrians, displaced signs, collage"
REFERENCE_SCALE = {"up": {"block_1": [0.5, 0.63, 0.64], "block_2": [0.7, 0.9, 1.0], "block_3": [0.8, 0.95, 1.0]}}


def text_prompt(style):
    return f"{STYLES[style]}, {PRESERVATION}"


def load_images(frame):
    with Image.open(frame / "source.png") as image:
        source = image.convert("RGB")
    with Image.open(frame / "canny.png") as image:
        edges = image.convert("RGB")
    if source.size != edges.size:
        raise ValueError(f"Image and control differ in size for {frame.name}")
    return source, edges


def build_pipeline(root, reference=False, offload=False):
    control = ControlNetModel.from_pretrained(
        root / "models/canny", torch_dtype=torch.float16, local_files_only=True,
    )
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        root / "models/sd15", controlnet=control, torch_dtype=torch.float16,
        local_files_only=True, safety_checker=None, feature_extractor=None,
    )
    if reference:
        pipe.load_ip_adapter(
            str(root / "ip"), subfolder="", weight_name="ip-adapter-plus_sd15.safetensors",
            image_encoder_folder=None, local_files_only=True,
        )
        pipe.set_ip_adapter_scale(REFERENCE_SCALE)
    if offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def use_inference_scheduler(pipe):
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)


def infer(pipe, source, edges, style, seed, strength=0.80, scale=1.06, **kwargs):
    image = pipe(
        prompt=text_prompt(style), negative_prompt=NEGATIVE, image=source, control_image=edges,
        width=source.width, height=source.height, strength=strength, controlnet_conditioning_scale=scale,
        num_inference_steps=28, guidance_scale=7, generator=torch.Generator("cpu").manual_seed(seed),
        **kwargs,
    ).images[0].convert("RGB")
    if source.size != image.size:
        raise RuntimeError(f"Unexpected output size for {style}")
    return image


def make_targets(args, groups):
    pipe = build_pipeline(args.root, reference=True)
    use_inference_scheduler(pipe)
    reference = load_file(args.root / "ip/reference-embeddings.safetensors")
    for style in STYLES:
        subdir = args.output / "teacher" / style
        subdir.mkdir(parents=True, exist_ok=True)
        for scene in groups["train"]:
            dest = subdir / f"{scene.name}.png"
            if dest.exists():
                continue
            source, edges = load_images(scene)
            if style == "watercolor":
                source = source.point([round(255 * (i / 255) ** 0.66) for i in range(256)] * 3)
            before = perf_counter()
            infer(pipe, source, edges, style, args.seed, 0.82, ip_adapter_image_embeds=[reference[style]]).save(dest)
            print(f"TARGET {style}/{scene.name} {perf_counter()-before:.2f}s", flush=True)


def image_tensor(image, centered):
    value = torch.from_numpy(np.asarray(image, dtype=np.float32).copy()).permute(2, 0, 1)[None].to("cuda", torch.float16)
    return value / 127.5 - 1 if centered else value / 255


def train_adapter(args, groups):
    torch.manual_seed(args.seed)
    pipe = build_pipeline(args.root)
    noise = DDPMScheduler.from_pretrained(args.root / "models/sd15", subfolder="scheduler", local_files_only=True)
    if noise.config.prediction_type != "epsilon":
        raise ValueError("This training routine requires the epsilon prediction checkpoint.")
    for model in (pipe.unet, pipe.vae, pipe.controlnet, pipe.text_encoder):
        model.requires_grad_(False).eval()
    with torch.no_grad():
        ids = pipe.tokenizer(text_prompt(args.style), return_tensors="pt", padding="max_length",
                            max_length=pipe.tokenizer.model_max_length).input_ids
        conditioning = pipe.text_encoder(ids.to("cuda"))[0].detach()
        cache = []
        for frame in groups["train"]:
            source, edges = load_images(frame)
            with Image.open(args.output / "teacher" / args.style / f"{frame.name}.png") as image:
                target = image.convert("RGB")
            assert source.size == target.size == edges.size
            latent = pipe.vae.encode(image_tensor(target, centered=True)).latent_dist.mode() * pipe.vae.config.scaling_factor
            cache.append((latent.detach(), image_tensor(edges, centered=False)))

    unet = pipe.unet
    unet.add_adapter(LoraConfig(
        r=args.rank, lora_alpha=args.rank, init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    ))
    trainable = []
    for name, parameter in unet.named_parameters():
        if parameter.requires_grad:
            if "lora_" not in name:
                raise RuntimeError(f"Found unexpected trainable parameter: {name}")
            parameter.data = parameter.data.float()
            trainable.append(parameter)
    assert trainable and not any(p.requires_grad for p in pipe.controlnet.parameters())
    unet.train()
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", init_scale=512)
    dataset_rng = np.random.default_rng(args.seed)
    schedule = dataset_rng.choice(len(cache), size=args.steps, replace=True)
    checkpoints = {60, args.steps}
    losses = []
    started = perf_counter()
    run = args.output / "checkpoints" / args.style / f"r{args.rank}"
    run.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    for step, index in enumerate(schedule, 1):
        latent, edges = cache[index]
        epsilon = torch.randn_like(latent)
        timestep = torch.randint(0, noise.config.num_train_timesteps, (1,), device="cuda")
        noisy = noise.add_noise(latent, epsilon, timestep)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            down, mid = pipe.controlnet(
                noisy, timestep, encoder_hidden_states=conditioning, controlnet_cond=edges,
                conditioning_scale=1.06, return_dict=False,
            )
        with torch.autocast("cuda", dtype=torch.float16):
            prediction = unet(noisy, timestep, encoder_hidden_states=conditioning,
                              down_block_additional_residuals=down, mid_block_additional_residual=mid).sample
            loss = F.mse_loss(prediction.float(), epsilon.float())
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach()))
        if step == 1 or step % 20 == 0 or step == args.steps:
            print(f"TRAIN {args.style} r{args.rank} {step}/{args.steps} loss20={np.mean(losses[-20:]):.5f} elapsed={perf_counter()-started:.1f}s", flush=True)
        if step in checkpoints:
            state = get_peft_model_state_dict(unet)
            if not any(torch.count_nonzero(x).item() for key, x in state.items() if ".lora_B." in key):
                raise RuntimeError("The LoRA B matrices were not updated.")
            converted = convert_state_dict_to_diffusers(state)
            pipe.save_lora_weights(run / f"step{step}", unet_lora_layers=converted, safe_serialization=True)

    result = dict(style=args.style, rank=args.rank, alpha=args.rank, learning_rate=args.lr,
                  steps=args.steps, seed=args.seed, examples=len(cache),
                  trainable_parameters=sum(p.numel() for p in trainable), losses=losses,
                  gpu=torch.cuda.get_device_name(), seconds=round(perf_counter()-started, 2),
                  torch_peak_allocated_gib=round(torch.cuda.max_memory_allocated()/1024**3, 3))
    (run / "train.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"TRAIN_PASS {args.style} r{args.rank}", flush=True)


def evaluate(args, groups):
    pipe = build_pipeline(args.root)
    use_inference_scheduler(pipe)
    for style in STYLES:
        arms = {"base": None}
        for rank in (4, 16):
            for step in (60, args.steps):
                arms[f"r{rank}-step{step}"] = args.output / "checkpoints" / style / f"r{rank}" / f"step{step}"
        for tag, path in arms.items():
            if path:
                pipe.load_lora_weights(path, weight_name="pytorch_lora_weights.safetensors", adapter_name="trial", local_files_only=True)
            try:
                for scene in groups["holdout"]:
                    dest = args.output / "evaluation" / style / scene.name
                    dest.mkdir(parents=True, exist_ok=True)
                    source, edges = load_images(scene)
                    infer(pipe, source, edges, style, args.seed).save(dest / f"{tag}.png")
                    print(f"EVAL {style}/{scene.name}/{tag}", flush=True)
            finally:
                if path:
                    pipe.unload_lora_weights()


def public_watercolor_sweep(args, groups):
    pipe = build_pipeline(args.root, reference=True, offload=args.offload)
    use_inference_scheduler(pipe)
    if args.offload:
        pipe.remove_all_hooks()
    adapter = args.root / "public-lora/fladdict-watercolor.safetensors"
    pipe.load_lora_weights(adapter.parent, weight_name=adapter.name, adapter_name="public", local_files_only=True)
    if args.offload:
        pipe.enable_model_cpu_offload()
    reference = load_file(args.root / "ip/reference-embeddings.safetensors")["watercolor"]
    for scene in groups["holdout"]:
        if scene.name not in ("city", "highway"):
            continue
        source, edges = load_images(scene)
        source = source.point([round(255 * (i / 255) ** 0.66) for i in range(256)] * 3)
        dest = args.output / "public-sweep" / scene.name
        dest.mkdir(parents=True, exist_ok=True)
        for strength in (0.80, 0.87):
            for scale in (0.0, 0.55, 0.95, 1.25):
                pipe.set_adapters("public", adapter_weights=scale)
                result = infer(pipe, source, edges, "watercolor", args.seed, strength, ip_adapter_image_embeds=[reference])
                result.save(dest / f"denoise-{strength:.2f}-lora-{scale:.2f}.png")
                print(f"PUBLIC {scene.name} denoise={strength} lora={scale}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("teacher", "train", "eval", "public"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("pilot-results"))
    parser.add_argument("--style", choices=STYLES)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--seed", type=int, default=348)
    parser.add_argument("--offload", action="store_true")
    config = parser.parse_args()
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    print(f"{config.stage} on {torch.cuda.get_device_name()}", flush=True)
    splits = split_inputs(config.root / "prepared")
    actions = {"teacher": make_targets, "train": train_adapter, "eval": evaluate, "public": public_watercolor_sweep}
    actions[config.stage](config, splits)
