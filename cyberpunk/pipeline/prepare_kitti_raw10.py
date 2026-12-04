"""Fetch a fixed KITTI Raw manifest by HTTP range, with drive-level exclusions."""
import argparse
import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from remotezip import RemoteZip


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclusions", type=Path, required=True)
    parser.add_argument("--reuse", type=Path, help="Reuse verified frames from the earlier ten-frame staging directory")
    args = parser.parse_args()
    evidence = json.loads(args.exclusions.read_text())
    excluded = {r["drive_id"] for r in evidence["excluded"]}
    drives = evidence["selected_drives"]
    count = len(drives)
    assert count in (10, 40) and len(set(drives)) == count and not set(drives) & excluded
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "exclusions.json").write_text(json.dumps(evidence, indent=2) + "\n")

    def prepare(pair):
        index, drive = pair
        stem = drive.removesuffix("_sync")
        date = stem[:10]
        url = f"https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/{stem}/{drive}.zip"
        folder = args.out / "frames" / stem
        folder.mkdir(parents=True, exist_ok=True)
        record_path = folder / "provenance.json"
        if record_path.exists():
            row = json.loads(record_path.read_text())
            assert row["drive_id"] == drive and row["archive_url"] == url
            assert all(sha(folder / f) == row[k] for f, k in (("source.png", "source_sha256"), ("canny.png", "canny_sha256")))
            assert row["index"] == index + 1 and Path(row["input_path"]) == folder
            return row
        if args.reuse:
            old = args.reuse / "frames" / stem
            if (old / "provenance.json").exists():
                row = json.loads((old / "provenance.json").read_text())
                assert row["drive_id"] == drive and row["archive_url"] == url
                for name, key in (("raw.png", "raw_sha256"), ("source.png", "source_sha256"),
                                  ("canny.png", "canny_sha256"), ("padding-mask.png", "padding_mask_sha256")):
                    assert sha(old / name) == row[key]
                    shutil.copy2(old / name, folder / name)
                row.update(index=index + 1, input_path=str(folder), reused_from=str(old))
                record_path.write_text(json.dumps(row, indent=2) + "\n")
                print("REUSED", index + 1, drive, flush=True)
                return row
        last_error = None
        for attempt in range(3):
            try:
                with RemoteZip(url, timeout=40) as archive:
                    members = sorted(n for n in archive.namelist()
                                     if n.startswith(f"{date}/{drive}/image_02/data/") and n.endswith(".png"))
                    assert len(members) > 0, f"No image_02 PNG frames in official archive: {drive}"
                    member = members[len(members) // 2]
                    assert archive.getinfo(member).file_size < 3_000_000
                    raw = archive.read(member)
                break
            except Exception as error:
                last_error = error
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", last_error
        with Image.open(BytesIO(raw)) as opened:
            original = opened.convert("RGB")
        assert original.width > 1000 and original.height > 300
        (folder / "raw.png").write_bytes(raw)
        # Fit the whole KITTI panorama into the old training canvas. Padding is
        # protected identically in both branches and is not a sky segmentation.
        fitted = ImageOps.contain(original, (832, 256), Image.Resampling.LANCZOS)
        left, top = (832 - fitted.width) // 2, (256 - fitted.height) // 2
        source = Image.new("RGB", (832, 256), "black")
        source.paste(fitted, (left, top))
        protected = np.ones((256, 832), bool)
        protected[top:top + fitted.height, left:left + fitted.width] = False
        source.save(folder / "source.png")
        Image.fromarray(protected.astype(np.uint8) * 255).save(folder / "padding-mask.png")
        gray = cv2.cvtColor(np.asarray(source), cv2.COLOR_RGB2GRAY)
        Image.fromarray(cv2.Canny(gray, 48, 105)).convert("RGB").save(folder / "canny.png")
        row = dict(index=index + 1, scene=stem, drive_id=drive, frame_id=Path(member).stem,
                   camera="image_02", dataset="KITTI Raw synced+rectified", archive_url=url,
                   archive_member=member, selection="middle color-left frame; one frame per distinct drive",
                   total_color_frames=len(members), original_size=list(original.size), output_size=[832, 256],
                   resize="aspect-preserving contain/LANCZOS + black padding", content_box=[left, top, left + fitted.width, top + fitted.height],
                   raw_sha256=hashlib.sha256(raw).hexdigest(), source_sha256=sha(folder / "source.png"),
                   canny_sha256=sha(folder / "canny.png"), padding_mask_sha256=sha(folder / "padding-mask.png"),
                   no_training_drive_overlap=True, input_path=str(folder))
        record_path.write_text(json.dumps(row, indent=2) + "\n")
        print("PREPARED", index + 1, drive, row["frame_id"], original.size, flush=True)
        return row

    with ThreadPoolExecutor(max_workers=3) as pool:
        records = sorted(pool.map(prepare, enumerate(drives)), key=lambda r: r["index"])
    assert len({r["raw_sha256"] for r in records}) == count
    assert not {r["drive_id"] for r in records} & excluded
    manifest = dict(dataset="KITTI Raw synced+rectified", count=count, purpose="fixed paired comparison; not a completed 160/40/40 protocol",
                    excluded_prior_images=evidence["excluded"], source_selection=evidence.get("selection_rule", "fixed drives before viewing model outputs"),
                    availability_replacements=evidence.get("availability_replacements", []),
                    size=[832, 256], all_training_and_previous_holdout_drives_excluded=True, records=records)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (args.out / "overview").mkdir(exist_ok=True)
    for start in range(0, count, 10):
        overview = Image.new("RGB", (2 * 832, 5 * (256 + 30)), "#101820")
        draw = ImageDraw.Draw(overview)
        for i, row in enumerate(records[start:start + 10]):
            x, y = i % 2 * 832, i // 2 * 286
            draw.text((x + 8, y + 8), f"{row['index']:02} {row['drive_id']} / {row['frame_id']}", fill="white")
            with Image.open(Path(row["input_path"]) / "source.png") as image:
                overview.paste(image.convert("RGB"), (x, y + 30))
        overview.save(args.out / "overview" / f"sources-{start+1:02}-{min(start+10,count):02}.jpg", quality=94)
        if start == 0:
            overview.save(args.out / "source-overview.jpg", quality=94)
    print(f"DATA PASS: {count} distinct Raw drives; no overlap with 16 training or 4 old holdout images/drives", flush=True)


if __name__ == "__main__":
    main()
