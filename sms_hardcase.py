"""Small SMS experiment on scenes whose Canny baseline changes important content."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from diffusers.optimization import get_cosine_schedule_with_warmup

from pilot import CAPTION, EDIT, SEED, cuda_check, save_png, sources
from sms_diagnostic import RainSMS, decode, write_json
from sms import SMSConfig


SELECTED = (
    "c9160b61-80e5089a.png",  # grass median becomes pavement
    "b33ced12-423ec0dc.png",  # truck changes class
    "c239f9d5-ba69ae6a.png",  # rider and motorcycle change
)
STEPS = 500
CASES = (
    {"name": "source_stronger_style", "initial": "source", "lr": 0.1, "lambda_dct": 0.0001},
    {"name": "canny_then_sms", "initial": "canny", "lr": 0.03, "lambda_dct": 0.002},
)


def verify(original, previous):
    indices = {path.name: i for i, path in enumerate(sources(original))}
    for name in SELECTED:
        if name not in indices:
            raise FileNotFoundError(f"Source image missing: {name}")
        for method in ("baseline", "sms"):
            with Image.open(previous / "results" / method / name) as image:
                if image.size != (768, 432):
                    raise ValueError(f"Unexpected {method} size: {name} {image.size}")
                image.verify()
    return indices


def latent(sms, path):
    with Image.open(path) as image:
        array = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to("cuda")
    h, w = tensor.shape[-2:]
    shape = (int(h * 512 / min(h, w)), int(w * 512 / min(h, w)))
    tensor = F.interpolate(tensor, shape, mode="bilinear", align_corners=False)
    return sms.encode_image(tensor).detach(), shape


def comparison(original, previous, work, name):
    panels = (
        (original / "data" / "clear_test" / name, "Source"),
        (previous / "results" / "baseline" / name, "LoRA + Canny"),
        (previous / "results" / "sms" / name, "Earlier SMS"),
        (work / "results" / "source_stronger_style" / name, "SMS source, stronger style"),
        (work / "snapshots" / "canny_then_sms" / Path(name).stem / "step-250.png", "Canny then SMS, 250 steps"),
        (work / "results" / "canny_then_sms" / name, "Canny then SMS, 500 steps"),
    )
    if not all(path.is_file() for path, _ in panels):
        return
    canvas = Image.new("RGB", (2304, 920), "#f5f5f5")
    draw = ImageDraw.Draw(canvas)
    for i, (path, label) in enumerate(panels):
        x, y = i % 3 * 768, i // 3 * 460
        with Image.open(path) as image:
            canvas.paste(image.convert("RGB").resize((768, 432), Image.Resampling.LANCZOS), (x, y + 28))
        draw.text((x + 10, y + 8), label, fill="#161616")
    save_png(canvas, work / "comparison" / name)


def run(original, previous, work, indices, checkpoint_hash):
    work.mkdir(parents=True, exist_ok=False)
    for name in ("results", "snapshots", "metrics", "comparison"):
        (work / name).mkdir()
    cuda_check(work)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    sms = RainSMS(SMSConfig(
        sd_pretrained_model_or_path=str(original / "models" / "sd15"),
        device="cuda:0", src_prompt=EDIT, tgt_prompt=CAPTION,
        guidance_scale=4.5, lora_path=str(original / "rain_lora"),
    ), original)
    fitting = [p for p in sms.unet.parameters() if p.requires_grad]
    if not fitting:
        raise RuntimeError("No trainable per-image SMS adapter")
    initial_weights = [p.detach().cpu().clone() for p in fitting]
    write_json(work / "manifest.json", {
        "images": SELECTED, "cases": CASES, "steps": STEPS,
        "seeds": {name: SEED + indices[name] for name in SELECTED},
        "lora_sha256": checkpoint_hash,
        "preprocessing": "bilinear, short edge 512",
        "hybrid_note": "Canny initialization with the original image as content anchor is a new test, not the paper's method.",
        "model_revisions": json.loads((original / "models" / "revisions.json").read_text()),
    })
    started_all = time.monotonic()
    for name in SELECTED:
        for case in CASES:
            started = time.monotonic()
            torch.manual_seed(SEED + indices[name])
            with torch.no_grad():
                for p, value in zip(fitting, initial_weights):
                    p.copy_(value)
                src, shape = latent(sms, original / "data" / "clear_test" / name)
                if case["initial"] == "canny":
                    initial, canny_shape = latent(sms, previous / "results" / "baseline" / name)
                    if canny_shape != shape or initial.shape != src.shape:
                        raise ValueError("Source and Canny latent sizes disagree")
                else:
                    initial = src
            target = initial.clone().requires_grad_(True)
            snapshots = work / "snapshots" / case["name"] / Path(name).stem
            save_png(decode(sms, target), snapshots / "step-000.png")
            image_opt = torch.optim.AdamW([target], lr=case["lr"])
            schedule = get_cosine_schedule_with_warmup(
                image_opt, num_warmup_steps=100, num_training_steps=int(STEPS * 1.5),
            )
            fake_opt = torch.optim.AdamW(fitting, lr=1e-3, weight_decay=0.0)
            trace = []
            print(f"START {name} {case['name']} input={shape} latent={list(src.shape)}", flush=True)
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
                        raise FloatingPointError(f"Non-finite result: {name} {case['name']} {step+1}")
                    result = decode(sms, target)
                    save_png(result, snapshots / f"step-{step+1:03d}.png")
                    trace.append({
                        "step": step + 1, "seconds": time.monotonic() - started,
                        "sms_loss": loss.item(), "fake_loss": fake_loss.item(),
                    })
                    print(f"STEP {name} {case['name']} {step+1}/{STEPS} {trace[-1]['seconds']:.1f}s", flush=True)
            save_png(result, work / "results" / case["name"] / name)
            write_json(work / "metrics" / f"{Path(name).stem}-{case['name']}.json", {
                "image": name, "case": case, "seed": SEED + indices[name],
                "steps": STEPS, "input_hw": shape, "output_wh": result.size,
                "seconds": time.monotonic() - started, "trace": trace,
            })
            print(f"DONE {name} {case['name']} {time.monotonic()-started:.1f}s", flush=True)
        comparison(original, previous, work, name)
    for name in SELECTED:
        for case in CASES:
            with Image.open(work / "results" / case["name"] / name) as image:
                image.verify()
        with Image.open(work / "comparison" / name) as image:
            image.verify()
    write_json(work / "completed.json", {
        "seconds": time.monotonic() - started_all,
        "images": len(SELECTED), "results": len(SELECTED) * len(CASES),
    })
    print(f"COMPLETE {len(SELECTED) * len(CASES)} results in {time.monotonic()-started_all:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("check", "run"))
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    original, previous, work = args.original.resolve(), args.previous.resolve(), args.work.resolve()
    indices = verify(original, previous)
    checkpoint = original / "rain_lora" / "pytorch_lora_weights.safetensors"
    checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    print(f"CHECK {len(SELECTED)} images, {len(CASES)} cases, {len(SELECTED)*len(CASES)} optimizations; LoRA {checksum}", flush=True)
    if args.stage == "run":
        run(original, previous, work, indices, checksum)


if __name__ == "__main__":
    main()
