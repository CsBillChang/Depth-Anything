import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class ResizePlan:
    orig_hw: tuple[int, int]
    scaled_hw: tuple[int, int]
    model_hw: tuple[int, int]
    inference_process_res: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch inference for train/val/test images and export depth NPZ files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/home/csbillchang/dataset/images"),
        help="Input image root directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/csbillchang/dataset/depth"),
        help="Output root directory.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(DEFAULT_SPLITS),
        help="Dataset splits to process under input-dir.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/DA3NESTED-GIANT-LARGE",
        help="Model path for DepthAnything3.from_pretrained.",
    )
    parser.add_argument(
        "--process-res",
        type=int,
        default=504,
        help="Long-side target for first-stage aspect-ratio resize.",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=14,
        help="Patch multiple used by model preprocessing.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Inference device.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing NPZ outputs instead of skipping them.",
    )
    return parser.parse_args()


def collect_images(input_dir: Path) -> list[Path]:
    return sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def collect_split_images(input_dir: Path, splits: list[str]) -> tuple[list[Path], list[str]]:
    image_paths: list[Path] = []
    missing_splits: list[str] = []
    for split in splits:
        split_dir = input_dir / split
        if not split_dir.is_dir():
            missing_splits.append(split)
            continue
        image_paths.extend(collect_images(split_dir))
    return sorted(image_paths), missing_splits


def normalize_depth(depth: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    finite_mask = np.isfinite(depth)
    output = np.zeros_like(depth, dtype=np.float32)
    if not finite_mask.any():
        return output

    finite_values = depth[finite_mask]
    d_min = float(finite_values.min())
    d_max = float(finite_values.max())
    if d_max <= d_min:
        return output

    output[finite_mask] = (depth[finite_mask] - d_min) / (d_max - d_min)
    return np.clip(output, 0.0, 1.0).astype(np.float32)


def nearest_multiple(value: int, base: int) -> int:
    down = (value // base) * base
    up = down + base
    if down == 0:
        return up
    return up if abs(up - value) <= abs(value - down) else down


def plan_two_stage_resize(
    orig_h: int, orig_w: int, process_res: int, patch_size: int = 14
) -> ResizePlan:
    scale = process_res / float(max(orig_h, orig_w))
    scaled_h = max(1, int(round(orig_h * scale)))
    scaled_w = max(1, int(round(orig_w * scale)))
    model_h = max(patch_size, nearest_multiple(scaled_h, patch_size))
    model_w = max(patch_size, nearest_multiple(scaled_w, patch_size))
    return ResizePlan(
        orig_hw=(orig_h, orig_w),
        scaled_hw=(scaled_h, scaled_w),
        model_hw=(model_h, model_w),
        inference_process_res=max(model_h, model_w),
    )


def _resize_rgb_image(image_rgb: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    src_h, src_w = image_rgb.shape[:2]
    dst_h, dst_w = target_hw
    if (src_h, src_w) == (dst_h, dst_w):
        return image_rgb
    src_area = src_h * src_w
    dst_area = dst_h * dst_w
    interpolation = cv2.INTER_CUBIC if dst_area > src_area else cv2.INTER_AREA
    return cv2.resize(image_rgb, (dst_w, dst_h), interpolation=interpolation)


def prepare_image_for_model(
    image_rgb: np.ndarray, scaled_hw: tuple[int, int], model_hw: tuple[int, int]
) -> np.ndarray:
    image_scaled = _resize_rgb_image(image_rgb, scaled_hw)
    image_model = _resize_rgb_image(image_scaled, model_hw)
    return image_model


def restore_depth_to_original_size(
    depth_model: np.ndarray, scaled_hw: tuple[int, int], orig_hw: tuple[int, int]
) -> np.ndarray:
    depth = np.asarray(depth_model, dtype=np.float32)
    scaled_h, scaled_w = scaled_hw
    orig_h, orig_w = orig_hw
    if depth.shape != (scaled_h, scaled_w):
        depth = cv2.resize(depth, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
    if (scaled_h, scaled_w) != (orig_h, orig_w):
        depth = cv2.resize(depth, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return depth.astype(np.float32)


def build_output_path(image_path: Path, input_root: Path, output_root: Path) -> Path:
    relative_parent = image_path.relative_to(input_root).parent
    return output_root / relative_parent / f"{image_path.stem}.npz"


def main() -> None:
    args = parse_args()
    input_dir: Path = args.input_dir
    output_dir: Path = args.output_dir

    if not input_dir.exists() or not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist or is not a directory: {input_dir}")

    image_paths, missing_splits = collect_split_images(input_dir, args.splits)
    if missing_splits:
        print(f"Missing split directories: {', '.join(missing_splits)}")
    if not image_paths:
        print(f"No images found in splits {args.splits} under: {input_dir}")
        return

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested with --device cuda, but torch.cuda.is_available() is False")
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)
    print(f"Using device: {device}")
    if device.type == "cpu":
        print("Warning: CUDA is unavailable; full DA3NESTED-GIANT-LARGE inference on CPU can be slow.")
    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained(args.model_path).to(device=device)

    total = len(image_paths)
    success = 0
    skipped = 0
    failures: list[str] = []

    for idx, image_path in enumerate(image_paths, start=1):
        try:
            npz_path = build_output_path(image_path, input_dir, output_dir)
            if npz_path.exists() and not args.overwrite:
                skipped += 1
                print(f"[{idx}/{total}] SKIP {npz_path}")
                continue

            image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise ValueError("Failed to load image with cv2.imread")
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            orig_h, orig_w = image_rgb.shape[:2]

            resize_plan = plan_two_stage_resize(
                orig_h=orig_h,
                orig_w=orig_w,
                process_res=args.process_res,
                patch_size=args.patch_size,
            )
            image_model = prepare_image_for_model(
                image_rgb,
                resize_plan.scaled_hw,
                resize_plan.model_hw,
            )

            prediction = model.inference(
                [image_model],
                process_res=resize_plan.inference_process_res,
                process_res_method="upper_bound_resize",
            )
            depth_model = prediction.depth[0]
            if torch.is_tensor(depth_model):
                depth_model = depth_model.detach().cpu().numpy()

            depth = restore_depth_to_original_size(
                depth_model=depth_model,
                scaled_hw=resize_plan.scaled_hw,
                orig_hw=resize_plan.orig_hw,
            )

            depth_norm = normalize_depth(depth)
            npz_path.parent.mkdir(parents=True, exist_ok=True)

            np.savez_compressed(npz_path, depth=depth_norm)

            success += 1
            scaled_h, scaled_w = resize_plan.scaled_hw
            model_h, model_w = resize_plan.model_hw
            print(
                f"[{idx}/{total}] OK  {image_path} | "
                f"orig={orig_h}x{orig_w} scaled={scaled_h}x{scaled_w} model={model_h}x{model_w}"
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{image_path}: {exc}")
            print(f"[{idx}/{total}] ERR {image_path} -> {exc}")

    print("\n=== Summary ===")
    print(f"Total:   {total}")
    print(f"Success: {success}")
    print(f"Skipped: {skipped}")
    print(f"Failed:  {len(failures)}")
    if failures:
        print("\nFailed files:")
        for item in failures:
            print(f"- {item}")


if __name__ == "__main__":
    main()
