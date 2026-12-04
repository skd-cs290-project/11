"""Format completed paired metric outputs without selecting or dropping images."""
import csv
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
s = json.loads((root / "summary.json").read_text())
p = json.loads((root / "protocol.json").read_text())
rows = list(csv.DictReader((root / "per_image.csv").open()))
assert len(rows) == s["n"] == 40
lines = ["KITTI Raw 40: LoRA+Canny vs selected semantic-only SMS", "",
         "Image generation job: 1102454",
         f"Metric job: {p['metric_job']}; Conda: {p['conda_env']}; GPU: {p['gpu']}",
         f"Metric script elapsed: {s['elapsed_seconds']:.2f} seconds (including model loading/checks)",
         f"Peak allocated CUDA memory: {s['peak_cuda_allocated_gb']:.3f} GiB", "",
         "All 40 source/baseline/SMS triples included. Lower content distance is better.",
         "SMS variant: semantic weighting enabled; spectrum regularization disabled.", "",
         "metric | baseline mean | SMS mean | SMS-baseline | change % | SMS lower/tie/higher"]
for name in ("lpips", "cfsd"):
    v = s[name]
    lines.append(f"{name} | {v['baseline_mean']:.6f} | {v['sms_mean']:.6f} | "
                 f"{v['mean_delta']:+.6f} | {-v['relative_mean_reduction_percent']:+.2f} | "
                 f"{v['sms_lower']}/{v['ties']}/{v['sms_higher']}")
    ci = v["paired_bootstrap_mean_delta_95_percentile_ci"]
    lines.append(f"  Medians: baseline {v['baseline_median']:.6f}, SMS {v['sms_median']:.6f}; "
                 f"paired mean-delta bootstrap 95% interval [{ci[0]:+.6f}, {ci[1]:+.6f}]")
lines += ["", "Previously identified visual examples (not removed from aggregate):"]
for row in rows:
    if int(row["index"]) in (10,32):
        lines.append(f"{int(row['index']):02d} {row['scene']}: " + "; ".join(
            f"{m} baseline={float(row['baseline_'+m]):.6f}, SMS={float(row['sms_'+m]):.6f}, "
            f"delta={float(row['delta_'+m]):+.6f}" for m in ("lpips","cfsd")))
lines += ["", "Protocol:",
          "- RGB; crop identical manifest content_box from all three images to remove padding.",
          "- LPIPS: official StyleID wrapper; AlexNet learned LPIPS v0.1; shorter-edge Resize(512), aspect preserved, [-1,1].",
          "- CFSD: unmodified StyleID PatchSimi; VGG19 ImageNet V1 features[11], native cropped size, ImageNet normalization.",
          "- CFSD is directional KL(original self-relations || output self-relations), upstream sum/batchmean reduction.",
          "- Float32, TF32 disabled, batch size 1. Identical inputs checked for near-zero distances.",
          "- Bootstrap resamples 40 paired drive/image records 10,000 times, seed 20261204.",
          "- Per-image file hashes and library/weight/code versions are in protocol.json and per_image.csv.",
          "", "Interpretation limits:",
          "- These metrics assess similarity/content preservation, not cyberpunk style or overall image quality.",
          "- Weaker stylization can reduce content distance. Neither metric measures road spill or vehicle displacement directly.",
          "- This is an exploratory 40-drive evaluation, not a blinded preference study or an official paper-benchmark score.",
          "- Scores depend on preprocessing, native resolution, backbone and CFSD reduction; do not compare numerically against unrelated tables.",
          "", "Pinned official implementation:", p["styleid_source"], ""]
(root / "RESULTS.txt").write_text("\n".join(lines))
print("\n".join(lines[:24]))
