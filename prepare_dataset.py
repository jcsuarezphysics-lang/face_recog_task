import argparse
from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError

from face_cropper import FaceCropper


DEFAULT_DATASET_DIR = "lfw_funneled"
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def iter_identity_dirs(dataset_dir: Path) -> Iterable[Path]:
    for path in sorted(dataset_dir.iterdir()):
        if path.is_dir():
            yield path


def build_output_path(image_path: Path) -> Path:
    return image_path.with_name(f"{image_path.stem}_cropped.jpg")


def process_dataset(
    dataset_dir: Path, overwrite: bool = False, dry_run: bool = False
) -> None:
    cropper = FaceCropper()
    stats = {
        "identities": 0,
        "images_scanned": 0,
        "images_cropped": 0,
        "skipped_existing": 0,
        "no_face": 0,
        "errors": 0,
    }

    for identity_dir in iter_identity_dirs(dataset_dir):
        stats["identities"] += 1
        for image_path in sorted(identity_dir.iterdir()):
            if not image_path.is_file():
                continue
            if image_path.suffix.lower() not in VALID_EXTENSIONS:
                continue
            if "_cropped" in image_path.stem:
                continue

            stats["images_scanned"] += 1
            output_path = build_output_path(image_path)

            if output_path.exists() and not overwrite:
                stats["skipped_existing"] += 1
                continue

            try:
                with Image.open(image_path) as image:
                    cropped_image = cropper.detect_and_crop(image)
            except (UnidentifiedImageError, OSError):
                stats["errors"] += 1
                print(f"[error] Could not open image: {image_path}")
                continue

            if cropped_image is None:
                stats["no_face"] += 1
                continue

            if dry_run:
                stats["images_cropped"] += 1
                continue

            try:
                cropped_image.save(output_path)
                stats["images_cropped"] += 1
            except Exception:
                stats["errors"] += 1
                print(f"[error] Could not save cropped image: {output_path}")

    print(f"Identities processed : {stats['identities']}")
    print(f"Images scanned       : {stats['images_scanned']}")
    print(f"Images cropped       : {stats['images_cropped']}")
    print(f"Skipped existing     : {stats['skipped_existing']}")
    print(f"No face detected     : {stats['no_face']}")
    print(f"Errors               : {stats['errors']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect faces and save cropped images for each identity folder."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(DEFAULT_DATASET_DIR),
        help=f"Path to dataset root folder (default: {DEFAULT_DATASET_DIR}).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-create cropped images even if output files already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run detection and counting without writing output images.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not args.dataset_dir.exists() or not args.dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {args.dataset_dir}")

    process_dataset(
        dataset_dir=args.dataset_dir,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )
