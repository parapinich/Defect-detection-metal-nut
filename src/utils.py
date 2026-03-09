from __future__ import annotations
"""
Utility functions for the Defect Detection AI project.
"""
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime


def get_image_info(image_path: str | Path) -> dict:
    """Get basic information about an image file."""
    image_path = Path(image_path)
    image = cv2.imread(str(image_path))
    if image is None:
        return {"error": f"Cannot load: {image_path}"}

    h, w, c = image.shape
    return {
        "path": str(image_path),
        "width": w,
        "height": h,
        "channels": c,
        "size_bytes": image_path.stat().st_size,
        "dtype": str(image.dtype),
    }


def timestamp() -> str:
    """Get current timestamp string for filenames."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def count_images_in_dir(directory: Path, extensions: tuple = (".png", ".jpg", ".jpeg", ".bmp")) -> int:
    """Count image files in a directory."""
    if not directory.exists():
        return 0
    return sum(1 for f in directory.iterdir() if f.suffix.lower() in extensions)


def list_images(directory: Path, extensions: tuple = (".png", ".jpg", ".jpeg", ".bmp")) -> list[Path]:
    """List all image files in a directory."""
    if not directory.exists():
        return []
    return sorted([f for f in directory.iterdir() if f.suffix.lower() in extensions])


def print_banner(text: str, char: str = "=", width: int = 60):
    """Print a formatted banner."""
    print(f"\n{char * width}")
    print(f"  {text}")
    print(f"{char * width}")


def print_dataset_stats(data_dir: Path):
    """Print dataset statistics."""
    print_banner("Dataset Statistics")
    for split in ["train", "val"]:
        split_dir = data_dir / split
        if not split_dir.exists():
            continue
        print(f"\n  📂 {split.upper()}:")
        total = 0
        for class_dir in sorted(split_dir.iterdir()):
            if class_dir.is_dir():
                count = count_images_in_dir(class_dir)
                total += count
                emoji = "✅" if class_dir.name == "ok" else "❌"
                print(f"     {emoji} {class_dir.name}: {count} images")
        print(f"     📊 Total: {total} images")
