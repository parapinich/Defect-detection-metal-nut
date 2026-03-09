from __future__ import annotations
"""
Inference/Prediction module for Defect Detection AI.
Supports single image, batch, and webcam prediction.
"""
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

from src.config import MODELS_DIR, IMAGE_SIZE, CONFIDENCE_THRESHOLD, CLASS_NAMES
from src.preprocessing import preprocess_image, load_and_preprocess
from src.utils import print_banner


class DefectDetector:
    """Defect detection using trained YOLOv8 classification model."""

    def __init__(self, model_path: str = None):
        """Initialize detector with trained model.

        Args:
            model_path: Path to model file. Uses models/best.pt if not specified.
        """
        if model_path is None:
            model_path = str(MODELS_DIR / "best.pt")

        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}\n"
                "Train a model first: python -m src.train"
            )

        self.model = YOLO(model_path)
        self.model_path = model_path
        print(f"✅ Model loaded from: {model_path}")

    def predict(self, image: np.ndarray, preprocess: bool = True) -> dict:
        """Predict defect on a single image.

        Args:
            image: BGR image as numpy array
            preprocess: Whether to apply preprocessing

        Returns:
            Dictionary with prediction results:
            {
                "class": "ok" or "defect",
                "confidence": float,
                "is_defect": bool,
                "all_probs": {class_name: probability}
            }
        """
        if preprocess:
            image = preprocess_image(image)

        # Run inference
        results = self.model(image, imgsz=IMAGE_SIZE, verbose=False)
        result = results[0]

        # Get probabilities
        probs = result.probs
        top1_idx = probs.top1
        top1_conf = float(probs.top1conf)

        # Map class index to name
        class_names = result.names
        predicted_class = class_names[top1_idx]

        # Build probability dict
        all_probs = {}
        for idx, name in class_names.items():
            all_probs[name] = float(probs.data[idx])

        is_defect = predicted_class == "defect"

        return {
            "class": predicted_class,
            "confidence": top1_conf,
            "is_defect": is_defect,
            "all_probs": all_probs,
        }

    def predict_from_file(self, image_path: str | Path) -> dict:
        """Predict defect on an image file.

        Args:
            image_path: Path to image file

        Returns:
            Prediction result dictionary
        """
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot load image: {image_path}")

        result = self.predict(image)
        result["image_path"] = str(image_path)
        return result

    def predict_batch(self, image_paths: list[str | Path]) -> list[dict]:
        """Predict defect on multiple images.

        Args:
            image_paths: List of image file paths

        Returns:
            List of prediction result dictionaries
        """
        results = []
        for path in image_paths:
            try:
                result = self.predict_from_file(path)
                results.append(result)
            except Exception as e:
                results.append({
                    "image_path": str(path),
                    "error": str(e)
                })
        return results

    def predict_from_bytes(self, image_bytes: bytes) -> dict:
        """Predict defect from raw image bytes.

        Args:
            image_bytes: Raw image bytes (e.g., from HTTP upload)

        Returns:
            Prediction result dictionary
        """
        # Decode image bytes
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Cannot decode image from bytes")

        return self.predict(image)


def run_demo(image_path: str = None):
    """Run a demo prediction."""
    print_banner("Defect Detection Demo")

    detector = DefectDetector()

    if image_path:
        result = detector.predict_from_file(image_path)
        _print_result(result)
    else:
        # Run on sample images from test set
        from src.config import DATASET_TEST_DIR

        print("\n🔍 Testing on sample images from each category:\n")
        for category in ["good", "bent", "color", "flip", "scratch"]:
            cat_dir = DATASET_TEST_DIR / category
            if cat_dir.exists():
                sample = sorted(cat_dir.glob("*.png"))[0]
                result = detector.predict_from_file(sample)
                expected = "ok" if category == "good" else "defect"
                match = "✅" if result["class"] == expected else "❌"
                print(f"  {match} [{category:>8s}] → {result['class']:>6s} "
                      f"(conf: {result['confidence']:.2%}) | "
                      f"Expected: {expected}")


def _print_result(result: dict):
    """Print a single prediction result."""
    if "error" in result:
        print(f"  ❌ Error: {result['error']}")
        return

    emoji = "❌ DEFECT" if result["is_defect"] else "✅ OK"
    print(f"\n  Result:     {emoji}")
    print(f"  Class:      {result['class']}")
    print(f"  Confidence: {result['confidence']:.2%}")
    print(f"  Probabilities:")
    for cls, prob in result["all_probs"].items():
        bar = "█" * int(prob * 30) + "░" * (30 - int(prob * 30))
        print(f"    {cls:>6s}: {bar} {prob:.2%}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run defect detection prediction")
    parser.add_argument("--image", type=str, default=None, help="Image file path")
    parser.add_argument("--model", type=str, default=None, help="Model file path")
    args = parser.parse_args()

    if args.model:
        detector = DefectDetector(args.model)
        if args.image:
            result = detector.predict_from_file(args.image)
            _print_result(result)
    else:
        run_demo(args.image)
