"""Run the selected cyberpunk baseline and semantic-only SMS on a staged manifest."""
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
from diffusers import DDIMScheduler
from peft import LoraConfig
from PIL import Image
from transformers import CLIPTokenizer

import sms_source_scan as engine
from pilot import NEGATIVE, build_pipeline, load_images, text_prompt, use_inference_scheduler
from sky_lock import apply_sky
from sms_smoke import encode, prompt_embeds


TRIAL = dict(name="semantic_only", init="source", iters=500, stop_after=300,
             lr=.04, lambda_dct=0, semantic_weight=True,
             spectrum_regularization=False, save_heatmaps=True, extra_snapshots=[250])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def contact_sheets(out, results):
    if not results:
        return
    # Earlier completed pages are unchanged; only refresh the current page.
    for start in range((len(results) - 1) // 5 * 5, len(results), 5):
        images, labels = [], []
        for record in results[start:start + 5]:
            scene, number = record["scene"], record["index"]
            for path, name in ((out / "inputs" / scene / "original.png", "Original"),
                               (out / "inputs" / scene / "baseline.png", "LoRA+Canny"),
                               (out / "semantic_only" / scene / "final.png", "SMS .04/300 no DCT")):
                images.append(read(path))
                labels.append(f"{number:02} {name}")
        engine.labelled_panel(images, labels, out / "overview" / f"samples-{start+1:02}-{start+len(results[start:start+5]):02}.jpg",
                               columns=3, width=512)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--sms-upstream", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--preflight-only", action="store_true")
    args = cli.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text())
    cases = sorted(manifest["records"], key=lambda r: r["index"])
    count = manifest["count"]
    assert count in (10, 40)
    excluded = {r["drive_id"] for r in manifest["excluded_prior_images"]}
    assert len(cases) == len({r["drive_id"] for r in cases}) == count
    assert [r["index"] for r in cases] == list(range(1, count + 1))
    assert not {r["drive_id"] for r in cases} & excluded
    assert manifest["dataset"] == "KITTI Raw synced+rectified"
    for row in cases:
        folder = Path(row["input_path"])
        assert folder.resolve().is_relative_to(args.data.resolve())
        for name, key in (("source.png", "source_sha256"), ("canny.png", "canny_sha256"),
                          ("padding-mask.png", "padding_mask_sha256"), ("raw.png", "raw_sha256")):
            assert digest(folder / name) == row[key], (row["scene"], name)
        source, edge = load_images(folder)
        assert source.size == edge.size == (832, 256)
        expected = cv2.Canny(cv2.cvtColor(np.asarray(source), cv2.COLOR_RGB2GRAY), 48, 105)
        assert np.array_equal(np.asarray(edge)[:, :, 0], expected)
    engine.TRIALS = (TRIAL,)
    engine.validate_inputs(args.root, args.sms_upstream, ())
    sys.path.insert(0, str(args.sms_upstream))
    from dct_util import dct_2d, low_pass
    engine.validate_equations(args.root, dct_2d, low_pass)
    positive = text_prompt("cyberpunk")
    tokenizer = CLIPTokenizer.from_pretrained(args.root / "models/sd15", subfolder="tokenizer", local_files_only=True)
    assert all(len(tokenizer(t).input_ids) <= tokenizer.model_max_length for t in (positive, NEGATIVE))
    if args.preflight_only:
        print(f"PREFLIGHT PASS: {count} Raw drives, training/holdout exclusion, raw/image/mask hashes, Canny, models and prompts", flush=True)
        return

    assert torch.cuda.is_available()
    torch.set_num_threads(3)
    torch.manual_seed(348)
    started = perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    weight = args.root / "remote-results/checkpoints/cyberpunk/r4/step180/pytorch_lora_weights.safetensors"
    config = dict(dataset=manifest["dataset"], total=count, data_manifest_sha256=digest(args.data / "manifest.json"),
                  cases=cases, trial=TRIAL, lora="cyberpunk/r4/step180", lora_sha256=digest(weight),
                  lora_weight=.62, canny=engine.CONTROL, cfg=engine.GUIDANCE,
                  baseline_steps=engine.STEPS, baseline_strength=.75, baseline_scheduler="DPM-Solver multistep/Karras",
                  positive_prompt=positive, negative_prompt=NEGATIVE, semantic_prompt=positive,
                  semantic_unconditional="", ip_adapter=False, sms_scheduler="DDIM/500",
                  fake_rank=8, fake_alpha=32, fake_lr=.001, image_lr_schedule="constant",
                  size=[832, 256], seed=348, sky_segmentation=False,
                  protected_region="letterbox padding only; same two-pixel transition as prior compositor",
                  torch_version=torch.__version__, cuda_version=torch.version.cuda,
                  deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                  cudnn_deterministic=torch.backends.cudnn.deterministic,
                  note="Exploratory KITTI pilot; wide input canvas differs from BDD 768x432. No pure dataset-only causal claim.")
    engine.write_json(args.out / "settings.json", config)
    shutil.copy2(args.data / "manifest.json", args.out / "data_manifest.json")
    shutil.copy2(args.data / "exclusions.json", args.out / "exclusions.json")
    code = args.out / "code"
    code.mkdir(exist_ok=True)
    for name in ("sms_dataset_pilot.py", "prepare_kitti_raw10.py", "sms_source_scan.py", "sms_smoke.py",
                 "pilot.py", "refine_cyberpunk.py", "sky_lock.py", "pairing.py", "dct_util.py"):
        shutil.copy2(Path(__file__).parent / name, code / name)

    pipe = build_pipeline(args.root, reference=False, offload=False)
    use_inference_scheduler(pipe)
    fake = copy.deepcopy(pipe.unet)
    fake.requires_grad_(False)
    fake.add_adapter(LoraConfig(r=8, lora_alpha=32, init_lora_weights="gaussian", target_modules=["to_q", "to_v"]))
    for name, p in fake.named_parameters():
        if p.requires_grad:
            assert "lora_" in name
            p.data = p.data.float()
    fake.train()
    assert not any(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in fake.modules())
    initial_fake = {n: p.detach().clone() for n, p in fake.named_parameters() if p.requires_grad}
    pipe.load_lora_weights(weight.parent, weight_name=weight.name, adapter_name="target", local_files_only=True)
    pipe.set_adapters("target", adapter_weights=.62)
    for model in (pipe.unet, pipe.vae, pipe.controlnet, pipe.text_encoder):
        model.requires_grad_(False)
        model.eval()
    schedule = DDIMScheduler.from_pretrained(args.root / "models/sd15", subfolder="scheduler", local_files_only=True)
    schedule.set_timesteps(500)
    cond, negative, empty = (prompt_embeds(pipe, t) for t in (positive, NEGATIVE, ""))
    results = []
    for i, row in enumerate(cases):
        scene = row["scene"]
        folder = Path(row["input_path"])
        source, edge = load_images(folder)
        pixels = np.asarray(source)
        with Image.open(folder / "padding-mask.png") as opened:
            protected = np.asarray(opened.convert("L")) >= 128
        t0 = perf_counter()
        with torch.inference_mode():
            base = pipe(prompt=positive, negative_prompt=NEGATIVE, image=source, control_image=edge,
                        width=source.width, height=source.height, strength=.75,
                        controlnet_conditioning_scale=engine.CONTROL, num_inference_steps=engine.STEPS,
                        guidance_scale=engine.GUIDANCE,
                        generator=torch.Generator("cpu").manual_seed(348)).images[0].convert("RGB")
        baseline_seconds = round(perf_counter() - t0, 2)
        baseline = Image.fromarray(apply_sky(pixels, np.asarray(base), protected))
        dest_input = args.out / "inputs" / scene
        dest_input.mkdir(parents=True, exist_ok=True)
        for image, name in ((source, "original.png"), (edge, "canny.png"), (base, "baseline-raw.png"), (baseline, "baseline.png")):
            image.save(dest_input / name)
        shutil.copy2(folder / "padding-mask.png", dest_input / "padding-mask.png")
        engine.write_json(dest_input / "provenance.json", row)
        print("BASELINE PASS", row["index"], scene, baseline_seconds, flush=True)
        item = dict(scene=scene, source=source, edge=edge, pixels=pixels, sky=protected,
                    src_latent=encode(pipe, source).detach().cpu())
        with torch.no_grad():
            for name, p in fake.named_parameters():
                if p.requires_grad:
                    p.copy_(initial_fake[name])
        torch.manual_seed(348 + i)
        final, record = engine.optimize(pipe, fake, schedule, dct_2d, low_pass, item,
                                         (cond, negative), TRIAL, args.out / "semantic_only" / scene,
                                         semantic_embeds=(cond, empty))
        record.update(index=row["index"], drive_id=row["drive_id"], frame_id=row["frame_id"],
                      noise_seed=348+i, baseline_seconds=baseline_seconds,
                      sky_locked=False, padding_locked=bool(protected.any()))
        x1, y1, x2, y2 = row["content_box"]
        record["baseline_content_metrics"] = engine.measures(pixels[y1:y2, x1:x2], np.asarray(baseline)[y1:y2, x1:x2])
        record["sms_content_metrics"] = engine.measures(pixels[y1:y2, x1:x2], np.asarray(final)[y1:y2, x1:x2])
        engine.write_json(args.out / "semantic_only" / scene / "settings.json", record)
        engine.labelled_panel([source, baseline, final],
            [f"{row['index']:02} Original KITTI Raw", "LoRA + Canny", "SMS semantic-only / lr .04 / step300"],
            args.out / "comparisons" / f"{row['index']:02}_{scene}.png", width=832)
        results.append(record)
        contact_sheets(args.out, results)
        engine.write_json(args.out / "progress.json", dict(completed=len(results), total=count, results=results,
                                                          seconds=round(perf_counter()-started, 2)))
    config.update(completed=len(results), seconds=round(perf_counter()-started, 2),
                  cuda_peak_gb=round(torch.cuda.max_memory_allocated()/1e9, 2),
                  overview_pages=[f"overview/samples-{i+1:02}-{min(i+5,count):02}.jpg" for i in range(0,count,5)])
    engine.write_json(args.out / "settings.json", config)
    assert len(results) == count
    print(f"PASS {count} KITTI Raw triptychs", args.out, flush=True)


if __name__ == "__main__":
    main()
