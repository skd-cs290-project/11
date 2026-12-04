from pathlib import Path


def split_inputs(root):
    groups = {name: sorted(path for path in (root / name).iterdir() if path.is_dir()) for name in ("train", "holdout")}
    overlap = {path.name for path in groups["train"]} & {path.name for path in groups["holdout"]}
    if overlap:
        raise ValueError(f"Scene ID overlap across splits: {sorted(overlap)}")
    for split, paths in groups.items():
        if not paths:
            raise ValueError(f"{split} has no frames")
        for frame in paths:
            for filename in ("source.png", "canny.png"):
                if not (frame / filename).is_file():
                    raise ValueError(f"Missing {filename} for {frame}")
    return groups
