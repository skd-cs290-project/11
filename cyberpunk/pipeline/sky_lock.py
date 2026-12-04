import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def apply_sky(source, styled, sky, *, feather_px=2):
    if source.shape != styled.shape or source.ndim != 3 or source.shape[2] != 3 or source.shape[:2] != sky.shape:
        raise ValueError("Source, stylized image and sky mask must have the same pixel coordinates.")
    mask = np.asarray(sky, dtype=bool)
    if not mask.any():
        return styled.copy()
    result = styled.copy()
    if feather_px > 0 and not mask.all():
        distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        transition = (~mask) & (distance < feather_px)
        weight = (1 - distance[transition] / feather_px)[:, None]
        result[transition] = np.rint(source[transition] * weight + styled[transition] * (1 - weight)).astype(np.uint8)
    result[mask] = source[mask]
    return result


class SkySegmenter:
    def __init__(self, model_path):
        import torch
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

        torch.set_num_threads(3)
        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(model_path, use_fast=False, local_files_only=True)
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            model_path, use_safetensors=True, local_files_only=True
        ).eval()
        self.sky_class = next(int(index) for index, name in self.model.config.id2label.items() if name.lower() == "sky")

    def predict(self, original):
        import torch.nn.functional as F

        with self.torch.inference_mode():
            data = self.processor(images=original, return_tensors="pt")
            logits = self.model(**data).logits
            logits = F.interpolate(logits, size=(original.height, original.width),
                                   mode="bilinear", align_corners=False)[0]
            score = logits.softmax(dim=0)[self.sky_class].numpy()
            mask = logits.argmax(dim=0).numpy() == self.sky_class
        return refine_boundary(np.asarray(original), mask, score)


def refine_boundary(source, predicted, confidence):
    if not predicted.any() or predicted.all():
        return predicted
    binary = predicted.astype(np.uint8)
    outer = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    inner = cv2.erode(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    anchors = inner.astype(bool) & (confidence >= 0.6)
    if not anchors.any() or outer.all():
        return predicted

    trimap = np.where(predicted, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    trimap[outer == 0] = cv2.GC_BGD
    trimap[anchors] = cv2.GC_FGD
    bg = np.zeros((1, 65), dtype=np.float64)
    fg = np.zeros_like(bg)
    cv2.grabCut(cv2.cvtColor(source, cv2.COLOR_RGB2BGR), trimap, None, bg, fg, 2, cv2.GC_INIT_WITH_MASK)
    return (trimap == cv2.GC_FGD) | (trimap == cv2.GC_PR_FGD)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--styled", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    selector = cli.add_mutually_exclusive_group(required=True)
    selector.add_argument("--model", type=Path)
    selector.add_argument("--mask", type=Path)
    cli.add_argument("--save-mask", type=Path)
    cli.add_argument("--feather", type=float, default=2)
    args = cli.parse_args()

    with Image.open(args.source) as original, Image.open(args.styled) as generated:
        original, generated = original.convert("RGB"), generated.convert("RGB")
        if args.mask is None:
            sky = SkySegmenter(args.model).predict(original)
        else:
            with Image.open(args.mask) as mask:
                sky = np.asarray(mask.convert("L")) >= 128
        result = apply_sky(np.asarray(original), np.asarray(generated), sky, feather_px=args.feather)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result).save(args.output)
    if args.save_mask:
        args.save_mask.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(sky.astype(np.uint8) * 255).save(args.save_mask)


if __name__ == "__main__":
    main()
