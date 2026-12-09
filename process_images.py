import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
METHODS = {
    "otsu": "Otsu",
    "adaptive_mean": "Adaptive Mean",
    "adaptive_gaussian": "Adaptive Gaussian",
}
ADAPTIVE_BLOCK_SIZE = 31
ADAPTIVE_C = 10
INVERT = False


def binarize(gray: np.ndarray, method: str) -> tuple[np.ndarray, float | None]:
    threshold_type = cv2.THRESH_BINARY_INV if INVERT else cv2.THRESH_BINARY

    if method == "Otsu":
        threshold, binary = cv2.threshold(
            gray, 0, 255, threshold_type | cv2.THRESH_OTSU
        )
        return binary, float(threshold)

    adaptive_method = (
        cv2.ADAPTIVE_THRESH_MEAN_C
        if method == "Adaptive Mean"
        else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    )
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        adaptive_method,
        threshold_type,
        ADAPTIVE_BLOCK_SIZE,
        ADAPTIVE_C,
    )
    return binary, None


def process_image(source: Path, output_dir: Path) -> tuple[int, list[str]]:
    try:
        with Image.open(source) as image:
            rgb = np.asarray(image.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        digest = hashlib.sha256()
        with source.open("rb") as image_file:
            for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
                digest.update(chunk)
    except (OSError, UnidentifiedImageError, ValueError, cv2.error) as exc:
        return 0, [f"{source.name}: unable to decode image ({exc})"]

    image_hash = digest.hexdigest()
    height, width = gray.shape
    completed = 0
    errors = []

    for folder, method in METHODS.items():
        try:
            binary, threshold = binarize(gray, method)
            method_dir = output_dir / folder
            method_dir.mkdir(parents=True, exist_ok=True)

            output_stem = f"{source.name}_kalvettu_binary"
            Image.fromarray(binary).save(method_dir / f"{output_stem}.png")

            experiment = {
                "project": "KALVETTU",
                "application": "Binarisation Studio",
                "version": "2.0.0",
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "input_filename": source.name,
                "input_sha256": image_hash,
                "dimensions": {"width": width, "height": height},
                "opencv_version": cv2.__version__,
                "settings": {
                    "method": method,
                    "block": ADAPTIVE_BLOCK_SIZE,
                    "c": ADAPTIVE_C,
                    "invert": INVERT,
                },
                "threshold_value": threshold,
                "notes": (
                    "Visual preprocessing experiment only; no OCR accuracy claim "
                    "is implied."
                ),
            }
            (method_dir / f"{output_stem}.json").write_text(
                json.dumps(experiment, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            completed += 1
        except (cv2.error, OSError, ValueError) as exc:
            errors.append(f"{source.name} ({method}): processing failed ({exc})")

    return completed, errors


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")

    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Binarize every supported image in a directory with Otsu, "
            "Adaptive Mean, and Adaptive Gaussian thresholding."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=project_dir.parent,
        help="Directory containing source images (default: the parent samples directory).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "outputs",
        help="Directory for method-specific results (default: ./outputs).",
    )
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not input_dir.is_dir():
        parser.error(f"input directory does not exist: {input_dir}")

    images = sorted(
        (
            path
            for path in input_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=lambda path: path.name.casefold(),
    )
    if not images:
        print(f"No supported images found in {input_dir}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    succeeded = 0
    failed = 0
    total_outputs = 0

    for index, source in enumerate(images, start=1):
        image_outputs, errors = process_image(source, output_dir)
        total_outputs += image_outputs
        if errors:
            failed += 1
            for error in errors:
                print(f"ERROR: {error}")
        else:
            succeeded += 1
            print(f"[{index}/{len(images)}] Processed {source.name}")

    print(
        f"Finished: {succeeded}/{len(images)} images processed, "
        f"{total_outputs} method outputs saved to {output_dir}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
