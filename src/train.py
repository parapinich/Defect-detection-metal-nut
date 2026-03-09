"""
Model training script using YOLOv8 Classification.
Trains a classification model to detect defects on metal nuts.
"""
import argparse
import shutil
from pathlib import Path
from ultralytics import YOLO

from src.config import (
    DATA_DIR, MODELS_DIR, RUNS_DIR,
    MODEL_NAME, IMAGE_SIZE, BATCH_SIZE,
    EPOCHS, PATIENCE, LEARNING_RATE
)
from src.utils import print_banner


def train(
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    image_size: int = IMAGE_SIZE,
    model_name: str = MODEL_NAME,
    resume: bool = False
):
    """Train YOLOv8 classification model.

    Args:
        epochs: Number of training epochs
        batch_size: Training batch size
        image_size: Input image size
        model_name: Base model name (e.g., yolov8n-cls.pt)
        resume: Whether to resume from last checkpoint
    """
    print_banner("Training Defect Detection Model")
    print(f"  Model:      {model_name}")
    print(f"  Epochs:     {epochs}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Image Size: {image_size}")
    print(f"  Dataset:    {DATA_DIR}")

    # Verify dataset exists
    train_dir = DATA_DIR / "train"
    val_dir = DATA_DIR / "val"

    if not train_dir.exists() or not val_dir.exists():
        print("\n❌ Dataset not found! Run prepare_dataset.py first:")
        print("   python -m src.prepare_dataset")
        return None

    # Count images
    train_count = sum(1 for _ in train_dir.rglob("*.png")) + sum(1 for _ in train_dir.rglob("*.jpg"))
    val_count = sum(1 for _ in val_dir.rglob("*.png")) + sum(1 for _ in val_dir.rglob("*.jpg"))
    print(f"  Train:      {train_count} images")
    print(f"  Val:        {val_count} images")

    # Load model
    if resume and (MODELS_DIR / "best.pt").exists():
        print(f"\n  📂 Resuming from: {MODELS_DIR / 'best.pt'}")
        model = YOLO(str(MODELS_DIR / "best.pt"))
    else:
        print(f"\n  📥 Loading base model: {model_name}")
        model = YOLO(model_name)

    # Train
    print_banner("Starting Training...")
    results = model.train(
        data=str(DATA_DIR),
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        patience=PATIENCE,
        lr0=LEARNING_RATE,
        project=str(RUNS_DIR),
        name="defect_detection",
        exist_ok=True,
        pretrained=True,
        verbose=True,
    )

    # Save best model
    best_model_src = Path(results.save_dir) / "weights" / "best.pt"
    best_model_dst = MODELS_DIR / "best.pt"

    if best_model_src.exists():
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_model_src, best_model_dst)
        print(f"\n  ✅ Best model saved to: {best_model_dst}")

    # Also save last model
    last_model_src = Path(results.save_dir) / "weights" / "last.pt"
    last_model_dst = MODELS_DIR / "last.pt"
    if last_model_src.exists():
        shutil.copy2(last_model_src, last_model_dst)

    print_banner("Training Complete! 🎉")
    print(f"  📊 Results saved to: {results.save_dir}")
    print(f"  🏆 Best model: {best_model_dst}")

    return results


def evaluate(model_path: str = None):
    """Evaluate the trained model on validation set.

    Args:
        model_path: Path to model file. Uses best.pt if not specified.
    """
    if model_path is None:
        model_path = str(MODELS_DIR / "best.pt")

    if not Path(model_path).exists():
        print(f"❌ Model not found: {model_path}")
        print("   Train a model first: python -m src.train")
        return None

    print_banner("Evaluating Model")
    model = YOLO(model_path)
    results = model.val(
        data=str(DATA_DIR),
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        project=str(RUNS_DIR),
        name="evaluation",
        exist_ok=True,
    )

    print_banner("Evaluation Complete! 📊")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Defect Detection Model")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE, help="Image size")
    parser.add_argument("--model", type=str, default=MODEL_NAME, help="Base model")
    parser.add_argument("--resume", action="store_true", help="Resume training")
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate")
    args = parser.parse_args()

    if args.eval_only:
        evaluate()
    else:
        train(
            epochs=args.epochs,
            batch_size=args.batch_size,
            image_size=args.image_size,
            model_name=args.model,
            resume=args.resume,
        )
