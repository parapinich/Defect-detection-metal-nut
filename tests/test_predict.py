"""
Basic tests for the defect detection prediction module.
"""
import sys
from pathlib import Path

# Add project root
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))


def test_config():
    """Test configuration module loads correctly."""
    from src.config import ROOT_DIR, DATASET_DIR, CLASS_NAMES
    assert ROOT_DIR.exists(), "ROOT_DIR should exist"
    assert DATASET_DIR.exists(), "Dataset directory should exist"
    assert len(CLASS_NAMES) == 2, "Should have 2 classes"
    print("✅ Config test passed")


def test_preprocessing():
    """Test image preprocessing pipeline."""
    import cv2
    import numpy as np
    from src.preprocessing import preprocess_image, resize_image

    # Create dummy image
    dummy = np.random.randint(0, 255, (500, 500, 3), dtype=np.uint8)

    # Test resize
    resized = resize_image(dummy, (224, 224))
    assert resized.shape == (224, 224, 3), f"Expected (224,224,3), got {resized.shape}"

    # Test full pipeline
    processed = preprocess_image(dummy)
    assert processed.shape == (224, 224, 3), f"Expected (224,224,3), got {processed.shape}"

    print("✅ Preprocessing test passed")


def test_utils():
    """Test utility functions."""
    from src.utils import timestamp, count_images_in_dir
    from src.config import DATASET_TRAIN_DIR

    ts = timestamp()
    assert len(ts) > 0, "Timestamp should not be empty"

    count = count_images_in_dir(DATASET_TRAIN_DIR / "good")
    assert count > 0, f"Should have images in train/good, got {count}"

    print("✅ Utils test passed")


def test_predict_module():
    """Test prediction module can be imported (without model)."""
    from src.predict import DefectDetector
    print("✅ Predict module import test passed")


if __name__ == "__main__":
    print("Running tests...\n")
    test_config()
    test_preprocessing()
    test_utils()
    test_predict_module()
    print("\n🎉 All tests passed!")
