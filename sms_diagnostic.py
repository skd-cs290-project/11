"""Small, offline SMS comparison using the already trained rain LoRA."""

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from diffusers.optimization import get_cosine_schedule_with_warmup

from pilot import CAPTION, EDIT, ROOT, SEED, cuda_check, load_shared_lora, save_png, sources

sys.path.insert(0, str(ROOT / "vendor" / "sms"))
from sms import SMS, SMSConfig


SELECTED = ("b20b69d2-7767e6b6.png", "c239f9d5-ba69ae6a.png")
STEPS = 500
CASES = (
    {"name": "reference512", "learning_rate": 0.1, "lambda_dct": 0.0005},
    {"name": "lower_lr", "learning_rate": 0.03, "lambda_dct": 0.0005},
    {"name": "stronger_content", "learning_rate": 0.1, "lambda_dct": 0.002},
)


class RainSMS(SMS):
    def __init__(self, config, original):
        self.original = original
        super().__init__(config)

    def load_lora_weights_civitai(self, pipeline_src, *_args, **_kwargs):
        teacher = copy.deepcopy(pipeline_src)
        load_shared_lora(teacher, self.original)
        return teacher.unet.eval(), teacher.text_encoder


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def verify(original, previous):
    images = sources(original)
    indices = {path.name: index for index, path in enumerate(images)}
    for name in SELECTED:
        if name not in indices:
            raise FileNotFoundError(f"Selected source is missing: {name}")
        for method in ("baseline", "sms"):
            with Image.open(previous / "results" / method / name) as image:
                if image.size != (768, 432):
                    raise ValueError(f"Unexpected existing output size: {method}/{name}")
                image.verify()
    return indices


def decode(sms, latent):
    with torch.no_grad():
        image = sms.decode_latent(latent)[0].permute(1, 2, 0).mul(255).round()
    return Image.fromarray(image.to(torch.uint8).cpu().numpy())


def comparison(original, previous, work, name):
    panels = [
        (original / "data" / "clear_test" / name, "Source"),
        (previous / "results" / "baseline" / name, "Existing Rain LoRA + Canny"),
        (previous / "results" / "sms" / name, "Existing SMS 768x432"),
    ]
    for case in CASES:
        label = f"SMS short512  lr={case['learning_rate']}  lambda={case['lambda_dct']}"
        panels.append((work / "results" / case["name"] / name, label))
    if not all(path.is_file() for path, _ in panels):
        return
    canvas = Image.new("RGB", (768 * 3, 460 * 2), "#f5f5f5")
    draw = ImageDraw.Draw(canvas)
    for index, (path, label) in enumerate(panels):
        x, y = index % 3 * 768, index // 3 * 460
        with Image.open(path) as image:
            canvas.paste(image.convert("RGB").resize((768, 432), Image.Resampling.LANCZOS), (x, y + 28))
        draw.text((x + 10, y + 8), label, fill="#161616")
    save_png(canvas, work / "comparison" / name)


def optimize(original, previous, work, indices):
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    sms = RainSMS(SMSConfig(
        sd_pretrained_model_or_path=str(original / "models" / "sd15"),
        device="cuda:0", src_prompt=EDIT, tgt_prompt=CAPTION, guidance_scale=4.5,
        lora_path=str(original / "rain_lora"),
    ), original)
    fitting = [parameter for parameter in sms.unet.parameters() if parameter.requires_grad]
    if not fitting:
        raise RuntimeError("SMS per-image adapter was not initialized")
    initial = [parameter.detach().cpu().clone() for parameter in fitting]
    for name in SELECTED:
        path = original / "data" / "clear_test" / name
        for case in CASES:
            case_name = case["name"]
            output = work / "results" / case_name / name
            metrics_path = work / "metrics" / f"{path.stem}-{case_name}.json"
            if output.exists() or metrics_path.exists():
                raise FileExistsError(f"Existing diagnostic output: {output}")
            started = time.monotonic()
            seed = SEED + indices[name]
            torch.manual_seed(seed)
            with torch.no_grad():
                for parameter, value in zip(fitting, initial):
                    parameter.copy_(value)
                with Image.open(path) as image:
                    array = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
                x = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to("cuda")
                height, width = x.shape[-2:]
                scale = 512 / min(height, width)
                resized = (int(height * scale), int(width * scale))
                x = F.interpolate(x, resized, mode="bilinear", align_corners=False)
                src = sms.encode_image(x).detach()
            target = src.clone().requires_grad_(True)
            snapshots = work / "snapshots" / case_name / path.stem
            save_png(decode(sms, target), snapshots / "step-000.png")
            image_opt = torch.optim.AdamW([target], lr=case["learning_rate"])
            schedule = get_cosine_schedule_with_warmup(
                image_opt, num_warmup_steps=100, num_training_steps=int(STEPS * 1.5),
            )
            fake_opt = torch.optim.AdamW(fitting, lr=1e-3, weight_decay=0.0)
            records = []
            print(f"START {name} {case_name} seed={seed} input={resized} latent={list(src.shape)}", flush=True)
            for step in range(STEPS):
                image_opt.zero_grad(set_to_none=True)
                loss = sms(target, src, method="sms", epoch_ratio=step / STEPS, lambda_dct=case["lambda_dct"])
                loss.backward()
                image_opt.step()
                schedule.step()
                fake_opt.zero_grad(set_to_none=True)
                fake_loss = sms(target, src, method="diffusion")
                fake_loss.backward()
                fake_opt.step()
                if (step + 1) % 50 == 0:
                    if not torch.isfinite(target).all().item() or not torch.isfinite(fake_loss).item():
                        raise FloatingPointError(f"Non-finite latent/loss: {name} {case_name} {step+1}")
                    result = decode(sms, target)
                    save_png(result, snapshots / f"step-{step+1:03d}.png")
                    record = {
                        "step": step + 1, "seconds": time.monotonic() - started,
                        "sms_loss": loss.item(), "fake_loss": fake_loss.item(),
                        "latent_delta_rms": (target.detach() - src).square().mean().sqrt().item(),
                    }
                    records.append(record)
                    print(f"STEP {name} {case_name} {step+1}/{STEPS} {record['seconds']:.1f}s", flush=True)
            save_png(result, output)
            write_json(metrics_path, {
                "image": name, "case": case, "seed": seed, "steps": STEPS,
                "input_hw": resized, "output_wh": result.size,
                "seconds": time.monotonic() - started, "trace": records,
            })
            print(f"DONE {name} {case_name} {time.monotonic()-started:.1f}s", flush=True)
        comparison(original, previous, work, name)
        print(f"COMPARISON {work / 'comparison' / name}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("check", "run"))
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    original, previous, work = args.original.resolve(), args.previous.resolve(), args.work.resolve()
    indices = verify(original, previous)
    checkpoint = original / "rain_lora" / "pytorch_lora_weights.safetensors"
    lora_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    print(f"CHECK 2 images, 3 cases, 6 optimizations; LoRA SHA256 {lora_sha256}", flush=True)
    if args.stage == "check":
        return
    work.mkdir(parents=True, exist_ok=True)
    for folder in ("metrics", "results", "snapshots", "comparison"):
        (work / folder).mkdir(exist_ok=True)
    cuda_check(work)
    started = time.monotonic()
    manifest = {
        "images": list(SELECTED), "cases": CASES, "steps": STEPS,
        "seeds": {name: SEED + indices[name] for name in SELECTED},
        "lora_sha256": lora_sha256, "original": str(original), "previous": str(previous),
        "preprocessing": "bilinear, short edge 512, official SMS sizing",
        "comparison_display_wh": [768, 432],
        "model_revisions": json.loads((original / "models" / "revisions.json").read_text()),
    }
    write_json(work / "manifest.json", manifest)
    optimize(original, previous, work, indices)
    for name in SELECTED:
        for case in CASES:
            with Image.open(work / "results" / case["name"] / name) as image:
                image.verify()
        with Image.open(work / "comparison" / name) as image:
            image.verify()
    write_json(work / "completed.json", {"seconds": time.monotonic()-started, "images": 2, "results": 6, "comparisons": 2})
    print(f"COMPLETE 6/6 diagnostic outputs in {time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
