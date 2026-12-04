import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from pilot import build_pipeline, load_images, use_inference_scheduler
from sky_lock import apply_sky


PROMPTS = {
    "cyan": (
        "daylight cyberpunk street, brushed titanium and dark glass, narrow cyan neon strips on existing "
        "facades and vehicles, ivory traffic lettering, matte charcoal asphalt, chrome curbs, "
        "original dashcam perspective, same lanes, car silhouettes and sign positions"
    ),
    "teal": (
        "sophisticated daylight cyberpunk concept art, teal edge lighting mounted on facades and cars, "
        "gunmetal body panels, slate blue glass, small warm white sign accents, dry graphite tarmac, "
        "original dashcam composition, existing lanes vehicles and signs"
    ),
    "cobalt": (
        "cinematic daylight cyberpunk, electric cobalt and turquoise accents on building panels and vehicles, "
        "metallic vehicles, sculpted architecture, crisp road markings, dark dry asphalt, "
        "original fixed dashcam view, exact existing lanes cars curbs and signs"
    ),
    "blue-amber": (
        "cinematic cyberpunk street, cobalt glass and brushed steel, crisp cyan light strips integrated into "
        "existing facades and cars, small warm ivory illuminated signs, dry graphite asphalt, "
        "fixed dashcam view, same lanes vehicles curbs and sign panels"
    ),
    "blue-hour": (
        "35mm windshield photograph, livable cyberpunk street at blue hour, weathered concrete, brushed steel "
        "vehicles with narrow LED tail lamps, damp asphalt, soft amber reflections, muted teal grey fog, "
        "curbside trees and ferns, original lanes and sign panels, detailed shadows"
    ),
    "wet-noir": (
        "realistic neo noir dashcam photograph, blue hour after rain, dark slate electric vehicles with slim "
        "light bars, wet paving with soft amber reflections, weathered steel and concrete, small street lights, "
        "leafy trees, planters, light grey mist, original road geometry"
    ),
    "street-cinema": (
        "35mm cyberpunk film still, rainy blue hour, realistic brushed titanium car bodies, fine white LED "
        "tail lamps, concrete buildings with restrained amber fixtures, moss and ferns beside curbs, "
        "glossy rain damp asphalt, soft teal gray haze, deep detailed shadows, original dashcam geometry"
    ),
    "biophilic-detail": (
        "elegant realistic cyberpunk photograph, rain soaked blue hour street, slate titanium electric vehicles, "
        "thin integrated white LED strips, green ferns and moss along sidewalks, weathered concrete balconies, "
        "small amber practicality lights, soft rain reflections, muted teal grey, same windshield perspective"
    ),
    "restrained-rain": (
        "photoreal cinematic cyberpunk, blue hour drizzle, titanium street vehicles with slim LED taillights, "
        "aged concrete and metal facades, foliage along sidewalks, small amber fixtures, smooth wet asphalt "
        "with subtle diffuse reflections, muted teal gray dusk, soft distant mist, same dashcam composition"
    ),
}
NEGATIVE = (
    "red glow, pink neon, magenta, orange bloom, lens flare, colored mist, colored sky, glowing asphalt, wet road, "
    "puddles, smeared light reflections, oversaturated, warped road, new cars, shifted signs, changed viewpoint"
)
BLUE_HOUR_NEGATIVE = (
    "neon overload, saturated red and blue, magenta sky, colored fog, glowing road paint, giant signs, "
    "holograms, random luminous text, lens flare, excessive bloom, crushed blacks, plastic, illustration, blurry, "
    "new cars, changed viewpoint, warped road, displaced signs"
)
SOFT_ROAD_NEGATIVE = (
    "neon overload, hard blue glow, red glow, lens flare, excessive bloom, luminous road paint, "
    "cobblestones, tiles, road grid, oversharpened, plastic, illustration, crushed blacks, "
    "random glowing text, new cars, changed perspective, shifted signs"
)
# Checkpoint, adapter weight, denoising strength, prompt.
PRESETS = {
    "cyan-early": ("step60", 0.56, 0.72, "cyan"),
    "cyan-trained": ("step180", 0.56, 0.72, "cyan"),
    "cyan-strong": ("step180", 0.72, 0.72, "cyan"),
    "cyan-high-denoise": ("step180", 0.56, 0.79, "cyan"),
    "teal-trained": ("step180", 0.56, 0.72, "teal"),
    "cobalt-trained": ("step180", 0.56, 0.72, "cobalt"),
    "facade-subtle": ("step180", 0.62, 0.75, "blue-amber"),
    "facade-balanced": ("step180", 0.62, 0.75, "blue-amber"),
    "facade-strong": ("step180", 0.74, 0.78, "blue-amber"),
    "blue-amber-text": ("step180", 0.74, 0.78, "blue-amber"),
    "blue-hour-light": ("step60", 0.34, 0.62, "blue-hour"),
    "blue-hour-steel": ("step180", 0.40, 0.66, "blue-hour"),
    "blue-hour-strong": ("step180", 0.54, 0.72, "blue-hour"),
    "wet-noir": ("step180", 0.45, 0.70, "wet-noir"),
    "wet-noir-facades": ("step180", 0.40, 0.69, "wet-noir"),
    "steel-rain": ("step180", 0.54, 0.58, "street-cinema"),
    "steel-rain-deep": ("step180", 0.60, 0.69, "street-cinema"),
    "biophilic-rain": ("step180", 0.56, 0.68, "biophilic-detail"),
    "restrained-rain": ("step180", 0.48, 0.65, "restrained-rain"),
    "restrained-rain-deep": ("step180", 0.54, 0.71, "restrained-rain"),
    "restrained-rain-facade": ("step180", 0.52, 0.67, "restrained-rain"),
    "blue-hour-final-light": ("step180", 0.38, 0.49, "restrained-rain"),
    "blue-hour-final-deep": ("step180", 0.43, 0.57, "restrained-rain"),
}
BLUE_HOUR_PALETTES = {"blue-hour", "wet-noir", "street-cinema", "biophilic-detail", "restrained-rain"}
REFERENCE_SCALES = {"facade-subtle": 0.44, "facade-balanced": 0.65, "facade-strong": 0.65,
                    "wet-noir-facades": 0.24, "restrained-rain-facade": 0.28}
CONTROL = 1.22
GUIDANCE = 7.0
STEPS = 30


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--sky", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--preset", action="append", choices=PRESETS)
    cli.add_argument("--seed", type=int, default=348)
    cli.add_argument("--init-style", type=Path)
    cli.add_argument("--init-blend", type=float, default=0.78)
    args = cli.parse_args()
    if not 0 <= args.init_blend <= 1:
        cli.error("--init-blend must be from 0 to 1")
    torch.set_num_threads(2)
    selected = {name: PRESETS[name] for name in (args.preset or PRESETS)}
    with_reference = any(name in REFERENCE_SCALES for name in selected)
    pipe = build_pipeline(args.root, reference=with_reference, offload=True)
    pipe.remove_all_hooks()
    use_inference_scheduler(pipe)
    reference = load_file(args.root / "ip/cyberpunk-facade-embeddings.safetensors")["facade"] if with_reference else None
    for checkpoint in sorted({config[0] for config in selected.values()}):
        adapter = args.root / "remote-results/checkpoints/cyberpunk/r4" / checkpoint
        pipe.load_lora_weights(adapter, weight_name="pytorch_lora_weights.safetensors",
                               adapter_name=checkpoint, local_files_only=True)
    pipe.enable_model_cpu_offload()
    for prompt in (*PROMPTS.values(), NEGATIVE, BLUE_HOUR_NEGATIVE, SOFT_ROAD_NEGATIVE):
        if len(pipe.tokenizer(prompt).input_ids) > pipe.tokenizer.model_max_length:
            raise ValueError(f"Truncated prompt: {prompt}")
    records = []
    for scene in ("city", "highway"):
        original, edges = load_images(args.root / "prepared/holdout" / scene)
        initial = original
        if args.init_style is not None:
            with Image.open(args.init_style / f"{scene}-cyberpunk.png") as previous:
                initial = Image.blend(original, previous.convert("RGB"), args.init_blend)
        source = np.asarray(original)
        with Image.open(args.sky / f"{scene}-sky-mask.png") as mask:
            sky = np.asarray(mask.convert("L")) > 0
        dest = args.out / scene
        dest.mkdir(parents=True, exist_ok=True)
        for name, (checkpoint, weight, strength, palette) in selected.items():
            pipe.set_adapters(checkpoint, adapter_weights=weight)
            blue_hour = palette in BLUE_HOUR_PALETTES
            control, guidance = (1.30, 6.2) if blue_hour else (CONTROL, GUIDANCE)
            negative = BLUE_HOUR_NEGATIVE if blue_hour else NEGATIVE
            if palette == "restrained-rain":
                negative = SOFT_ROAD_NEGATIVE
            scale = REFERENCE_SCALES.get(name, 0)
            reference_args = {}
            if with_reference:
                pipe.set_ip_adapter_scale({"up": {"block_2": [scale * 0.4, scale * 0.65, scale * 0.85],
                                                 "block_3": [scale * 0.58, scale * 0.86, scale]}})
                reference_args["ip_adapter_image_embeds"] = [reference]
            started = perf_counter()
            output = pipe(
                prompt=PROMPTS[palette], negative_prompt=negative,
                image=initial, control_image=edges, width=original.width, height=original.height,
                strength=strength, controlnet_conditioning_scale=control, num_inference_steps=STEPS,
                guidance_scale=guidance, generator=torch.Generator("cpu").manual_seed(args.seed), **reference_args,
            ).images[0].convert("RGB")
            result = apply_sky(source, np.asarray(output), sky)
            file = dest / f"{name}.png"
            Image.fromarray(result).save(file)
            with Image.open(file) as saved:
                assert saved.size == original.size and np.array_equal(np.asarray(saved)[sky], source[sky])
            seconds = round(perf_counter() - started, 2)
            records.append(dict(scene=scene, preset=name, checkpoint=f"r4/{checkpoint}",
                                lora_weight=weight, denoise=strength, palette=palette, facade_reference_scale=scale,
                                cfg=guidance, controlnet=control, negative_prompt=negative,
                                seconds=seconds, sky_pixels=int(sky.sum()), sky_pixels_changed=0))
            print(f"{scene}/{name} {seconds}s", flush=True)
    (args.out / "settings.json").write_text(json.dumps({
        "controlnet": CONTROL, "guidance": GUIDANCE, "steps": STEPS, "seed": args.seed,
        "scheduler": "DPM-Solver multistep with Karras sigmas", "positive_prompts": PROMPTS,
        "negative_prompt": NEGATIVE, "variants": records,
        "initial_style_directory": str(args.init_style) if args.init_style else None,
        "initial_style_blend": args.init_blend if args.init_style else 0,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"PASS {len(records)} cyberpunk renders", flush=True)


if __name__ == "__main__":
    main()
