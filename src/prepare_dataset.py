"""
Dataset preparation script.
Converts MVTec Anomaly Detection format to YOLOv8 Classification format.

MVTec format:
  train/good/           → Normal samples for training
  test/good/            → Normal test samples
  test/bent/            → Defective test samples (bent)
  test/color/           → Defective test samples (color)
  test/flip/            → Defective test samples (flip)
  test/scratch/         → Defective test samples (scratch)

YOLOv8 Classification format:
  data/train/ok/        → Normal training images
  data/train/defect/    → Defective training images
  data/val/ok/          → Normal validation images
  data/val/defect/      → Defective validation images
"""
import shutil
import random
from pathlib import Path

from src.config import (
    DATASET_TRAIN_DIR, DATASET_TEST_DIR, DATA_DIR,
    DATA_TRAIN_DIR, DATA_VAL_DIR, DEFECT_TYPES, ensure_dirs
)
from src.preprocessing import load_and_preprocess
from src.utils import print_banner, print_dataset_stats, count_images_in_dir
import cv2


def prepare_dataset(
    val_split: float = 0.3,
    preprocess: bool = True,
    seed: int = 42
):
    """Prepare dataset from MVTec format to YOLOv8 classification format.

    Args:
        val_split: Fraction of defect images to use for validation
        preprocess: Whether to apply preprocessing to images
        seed: Random seed for reproducibility
    """
    random.seed(seed)
    ensure_dirs()

    print_banner("Preparing Dataset: MVTec → YOLOv8 Classification")

    # -----------------------------------------------------------
    # 1. Process GOOD (OK) images
    # -----------------------------------------------------------
    print("\n📦 Processing OK (good) images...")

    # Train good → train/ok (use 80% for train, 20% for val)
    good_train_images = sorted((DATASET_TRAIN_DIR / "good").glob("*.png"))
    random.shuffle(good_train_images)

    split_idx = int(len(good_train_images) * (1 - val_split))
    train_good = good_train_images[:split_idx]
    val_good = good_train_images[split_idx:]

    # Also add test/good to validation
    test_good_images = sorted((DATASET_TEST_DIR / "good").glob("*.png"))

    print(f"   Train OK: {len(train_good)} images (from train/good)")
    print(f"   Val OK:   {len(val_good)} + {len(test_good_images)} = {len(val_good) + len(test_good_images)} images")

    # Copy train good images
    for img_path in train_good:
        _copy_image(img_path, DATA_TRAIN_DIR / "ok" / img_path.name, preprocess)

    # Copy val good images
    for img_path in val_good:
        _copy_image(img_path, DATA_VAL_DIR / "ok" / img_path.name, preprocess)

    for img_path in test_good_images:
        _copy_image(img_path, DATA_VAL_DIR / "ok" / f"test_{img_path.name}", preprocess)

    # -----------------------------------------------------------
    # 2. Process DEFECT images
    # -----------------------------------------------------------
    print("\n📦 Processing DEFECT images...")

    all_defect_images = []
    for defect_type in DEFECT_TYPES:
        defect_dir = DATASET_TEST_DIR / defect_type
        if defect_dir.exists():
            images = sorted(defect_dir.glob("*.png"))
            all_defect_images.extend([(img, defect_type) for img in images])
            print(f"   Found {len(images)} images in test/{defect_type}/")

    # Shuffle and split defect images
    random.shuffle(all_defect_images)
    split_idx = int(len(all_defect_images) * (1 - val_split))
    train_defect = all_defect_images[:split_idx]
    val_defect = all_defect_images[split_idx:]

    print(f"\n   Train DEFECT: {len(train_defect)} images")
    print(f"   Val DEFECT:   {len(val_defect)} images")

    # Copy defect train images
    for img_path, defect_type in train_defect:
        dst_name = f"{defect_type}_{img_path.name}"
        _copy_image(img_path, DATA_TRAIN_DIR / "defect" / dst_name, preprocess)

    # Copy defect val images
    for img_path, defect_type in val_defect:
        dst_name = f"{defect_type}_{img_path.name}"
        _copy_image(img_path, DATA_VAL_DIR / "defect" / dst_name, preprocess)

    # -----------------------------------------------------------
    # 3. Print final statistics
    # -----------------------------------------------------------
    print_dataset_stats(DATA_DIR)
    print_banner("Dataset Preparation Complete! ✅")


def _copy_image(src: Path, dst: Path, preprocess: bool):
    """Copy image, optionally applying preprocessing."""
    if preprocess:
        image = cv2.imread(str(src))
        if image is not None:
            from src.preprocessing import preprocess_image
            processed = preprocess_image(image)
            cv2.imwrite(str(dst), processed)
        else:
            shutil.copy2(src, dst)
    else:
        shutil.copy2(src, dst)


def clean_dataset():
    """Remove prepared dataset directory."""
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
        print("🗑️  Cleaned prepared dataset directory")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Prepare dataset for YOLOv8 classification")
    parser.add_argument("--no-preprocess", action="store_true", help="Skip preprocessing")
    parser.add_argument("--val-split", type=float, default=0.3, help="Validation split ratio")
    parser.add_argument("--clean", action="store_true", help="Clean existing prepared data first")
    args = parser.parse_args()

    if args.clean:
        clean_dataset()

    prepare_dataset(
        val_split=args.val_split,
        preprocess=not args.no_preprocess
    )
