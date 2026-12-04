"""Paired content evaluation using pinned, unmodified StyleID metric classes."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision.transforms import Compose, Resize, ToTensor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))
import image_metrics


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def validate(root):
    manifest = json.loads((root / "data_manifest.json").read_text())
    records = manifest["records"]
    assert len(records) == 40
    assert [r["index"] for r in records] == list(range(1, 41))
    assert len({r["drive_id"] for r in records}) == 40
    pairs = []
    for r in records:
        scene = r["scene"]
        paths = {"original": root / "inputs" / scene / "original.png",
                 "baseline": root / "inputs" / scene / "baseline.png",
                 "sms": root / "semantic_only" / scene / "final.png"}
        hashes = {k: digest(p) for k, p in paths.items()}
        assert hashes["original"] == r["source_sha256"], scene
        box = tuple(r["content_box"])
        for path in paths.values():
            with Image.open(path) as im:
                assert im.size == (832, 256), (path, im.size)
                assert 0 <= box[0] < box[2] <= im.width
                assert 0 <= box[1] < box[3] <= im.height
                im.verify()
        pairs.append((r, paths, hashes))
    return pairs


def summarize(rows):
    out = {"n": len(rows), "lower_is_better": True, "delta_definition": "SMS minus baseline"}
    # Resample paired image/drive records, rather than individual method outputs.
    rng = np.random.default_rng(20261204)
    draws = rng.integers(0, len(rows), size=(10000, len(rows)))
    for metric in ("lpips", "cfsd"):
        baseline = np.array([r[f"baseline_{metric}"] for r in rows])
        sms = np.array([r[f"sms_{metric}"] for r in rows])
        delta = sms - baseline
        ci = np.quantile(delta[draws].mean(axis=1), [.025, .975])
        tol = 1e-6
        out[metric] = {
            "baseline_mean": float(baseline.mean()), "sms_mean": float(sms.mean()),
            "baseline_median": float(np.median(baseline)), "sms_median": float(np.median(sms)),
            "mean_delta": float(delta.mean()), "median_delta": float(np.median(delta)),
            "relative_mean_reduction_percent": float(100 * (1 - sms.mean() / baseline.mean())),
            "paired_bootstrap_mean_delta_95_percentile_ci": ci.tolist(),
            "bootstrap_seed": 20261204, "bootstrap_resamples": 10000,
            "sms_lower": int((delta < -tol).sum()), "ties": int((np.abs(delta) <= tol).sum()),
            "sms_higher": int((delta > tol).sum()), "tie_absolute_tolerance": tol,
            "most_reduced_indices": [rows[i]["index"] for i in np.argsort(delta)[:5]],
            "most_increased_indices": [rows[i]["index"] for i in np.argsort(delta)[-5:][::-1]],
        }
    out["both_metrics_sms_lower_indices"] = [r["index"] for r in rows
        if r["delta_lpips"] < -1e-6 and r["delta_cfsd"] < -1e-6]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    pairs = validate(args.results)
    print(f"DATA PASS: {len(pairs)} complete, uniquely paired drives; source hashes checked", flush=True)
    if args.preflight:
        return
    assert args.out is not None
    args.out.mkdir(parents=True, exist_ok=True)
    assert not (args.out / "per_image.csv").exists(), "Refusing to overwrite completed evaluation"
    # Compute nodes redirect XDG_CACHE_HOME into node-local container storage.
    # Pin the shared cache populated and hash-checked on the login node.
    torch.hub.set_dir("/public/home/fuyj2026/.cache/torch/hub")
    for filename in ("alexnet-owt-7be5be79.pth", "vgg19-dcbb9e9d.pth"):
        assert (Path(torch.hub.get_dir()) / "checkpoints" / filename).is_file(), filename
    assert torch.cuda.is_available(), "A CUDA allocation is required"
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    started = time.time()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    assert "A40" in gpu_name or "TITAN RTX" in gpu_name, gpu_name
    assert torch.cuda.get_device_properties(0).total_memory >= 20 * 1024**3
    probe = torch.ones((32, 32), device=device)
    assert (probe @ probe).mean().item() == 32
    lpips = image_metrics.LPIPS().to(device).eval().requires_grad_(False)
    cfsd = image_metrics.PatchSimi(device=device).to(device).eval().requires_grad_(False)
    lpips_transform = Compose([Resize(512), ToTensor()])
    cfsd_transform = ToTensor()
    provenance = {
        "input_generation_job": "1102454", "metric_job": os.getenv("SLURM_JOB_ID"),
        "source_results": str(args.results), "styleid_commit": "d4ea655dc1f7b19e0eac9553ad087132d18bb96f",
        "styleid_source": "https://github.com/jiwoogit/StyleID/tree/d4ea655dc1f7b19e0eac9553ad087132d18bb96f/evaluation",
        "classes": {"lpips": "image_metrics.LPIPS: alexnet LPIPS v0.1, 2*x-1",
                    "cfsd": "image_metrics.PatchSimi: torchvision VGG19 ImageNet1K V1, features[11], KL(original relations || output relations), upstream batchmean"},
        "preprocessing": {"common": "RGB; identical manifest content_box crop removes letterboxing; no center crop",
                          "lpips": "upstream Resize(512) shorter edge, bilinear PIL, preserve aspect ratio; ToTensor [0,1], wrapper to [-1,1]",
                          "cfsd": "upstream ToTensor only, native cropped resolution; ImageNet mean/std in PatchSimi"},
        "float_dtype": "float32; TF32 disabled", "batch_size": 1,
        "python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
        "lpips_version": importlib.metadata.version("lpips"), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "hostname": platform.node(), "cpu_threads": torch.get_num_threads(),
        "torch_hub_cache": torch.hub.get_dir(),
        "code_sha256": digest(__file__),
        "vendor_sha256": {p.name: digest(p) for p in (HERE / "vendor").glob("*.py")},
        "manifest_sha256": digest(args.results / "data_manifest.json"),
        "limitations": ["Content preservation only; neither metric assesses cyberpunk style or overall preference.",
                        "KITTI 40 exploratory evaluation, settings previously selected on other examples; not a preregistered blind test.",
                        "Scores use cropped KITTI aspect ratio/resolution; not directly comparable with paper tables on other datasets.",
                        "Selected SMS variant has semantic weighting on and spectrum regularization off."],
    }
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    provenance["backbone_weights_sha256"] = {name: digest(cache / name)
        for name in ("alexnet-owt-7be5be79.pth", "vgg19-dcbb9e9d.pth")}
    import lpips as lpips_package
    linear_path = Path(lpips_package.__file__).parent / "weights" / "v0.1" / "alex.pth"
    provenance["lpips_linear_weights_sha256"] = digest(linear_path)
    with torch.inference_mode():
        # Small exact-identity checks validate preprocessing, weight loading and CUDA execution.
        small = torch.linspace(0, 1, 3*64*64, device=device).reshape(1,3,64,64)
        checks = {"lpips_identity": lpips(small,small).item(), "cfsd_identity": cfsd(small,small).item()}
        assert abs(checks["lpips_identity"]) < 1e-5 and abs(checks["cfsd_identity"]) < 1e-4, checks
        provenance["identity_checks"] = checks
        write_json(args.out / "protocol.json", provenance)
        rows = []
        for rec, paths, hashes in pairs:
            before = time.time()
            images = {}
            for method, path in paths.items():
                with Image.open(path) as im:
                    images[method] = im.convert("RGB").crop(tuple(rec["content_box"]))
            row = {"index": rec["index"], "scene": rec["scene"], "drive_id": rec["drive_id"],
                   "frame_id": rec["frame_id"], "content_box": json.dumps(rec["content_box"]),
                   **{f"{k}_sha256": v for k,v in hashes.items()}}
            for name, transform, metric in (("lpips", lpips_transform, lpips), ("cfsd", cfsd_transform, cfsd)):
                tensors = {k: transform(v).unsqueeze(0).to(device) for k,v in images.items()}
                row[f"{name}_input_hw"] = json.dumps(list(tensors["original"].shape[-2:]))
                for method in ("baseline", "sms"):
                    value = metric(tensors[method], tensors["original"]).item()
                    assert np.isfinite(value), (rec["index"], name, method, value)
                    row[f"{method}_{name}"] = value
                row[f"delta_{name}"] = row[f"sms_{name}"] - row[f"baseline_{name}"]
                del tensors
            row["seconds"] = time.time() - before
            rows.append(row)
            write_json(args.out / "progress.json", {"completed": len(rows), "total":40, "rows": rows})
            print(json.dumps({k: row[k] for k in ("index","baseline_lpips","sms_lpips","baseline_cfsd","sms_cfsd","seconds")}), flush=True)
    with (args.out / "per_image.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = summarize(rows)
    result["elapsed_seconds"] = time.time() - started
    result["peak_cuda_allocated_gb"] = torch.cuda.max_memory_allocated() / 1024**3
    result["protocol_file"] = "protocol.json"
    write_json(args.out / "summary.json", result)
    print("COMPLETE " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
