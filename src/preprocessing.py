from __future__ import annotations
"""
Image preprocessing module using OpenCV.
Provides preprocessing pipeline for training and inference.
"""
import cv2
import numpy as np
from pathlib import Path
from src.config import PREPROCESS_SIZE, CLAHE_CLIP_LIMIT, CLAHE_GRID_SIZE


def resize_image(image: np.ndarray, size: tuple = PREPROCESS_SIZE) -> np.ndarray:
    """Resize image to target size with aspect ratio preservation and padding."""
    h, w = image.shape[:2]
    target_w, target_h = size

    # Compute scale factor
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    # Resize
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Pad to target size (center padding)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    return canvas


def normalize_brightness(image: np.ndarray) -> np.ndarray:
    """Normalize image brightness and contrast."""
    # Convert to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a, b = cv2.split(lab)

    # Normalize L channel
    l_channel = cv2.normalize(l_channel, None, 0, 255, cv2.NORM_MINMAX)

    # Merge back
    lab = cv2.merge([l_channel, a, b])
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    return result


def apply_clahe(image: np.ndarray,
                clip_limit: float = CLAHE_CLIP_LIMIT,
                grid_size: tuple = CLAHE_GRID_SIZE) -> np.ndarray:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).

    Enhances local contrast to make defects more visible.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a, b = cv2.split(lab)

    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    l_channel = clahe.apply(l_channel)

    # Merge and convert back
    lab = cv2.merge([l_channel, a, b])
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    return result


def denoise(image: np.ndarray) -> np.ndarray:
    """Apply gentle denoising to reduce noise while preserving edges."""
    return cv2.fastNlMeansDenoisingColored(image, None, 5, 5, 7, 21)


def preprocess_image(image: np.ndarray,
                     size: tuple = PREPROCESS_SIZE,
                     use_clahe: bool = True,
                     use_denoise: bool = False) -> np.ndarray:
    """Full preprocessing pipeline.

    Args:
        image: Input BGR image (numpy array)
        size: Target size (width, height)
        use_clahe: Whether to apply CLAHE enhancement
        use_denoise: Whether to apply denoising

    Returns:
        Preprocessed BGR image
    """
    # Step 1: Resize
    result = resize_image(image, size)

    # Step 2: Normalize brightness
    result = normalize_brightness(result)

    # Step 3: CLAHE enhancement (makes defects more visible)
    if use_clahe:
        result = apply_clahe(result)

    # Step 4: Optional denoising
    if use_denoise:
        result = denoise(result)

    return result


def load_and_preprocess(image_path: str | Path, **kwargs) -> np.ndarray:
    """Load an image from path and apply preprocessing.

    Args:
        image_path: Path to the image file
        **kwargs: Additional arguments passed to preprocess_image

    Returns:
        Preprocessed BGR image

    Raises:
        FileNotFoundError: If image file doesn't exist
        ValueError: If image cannot be loaded
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot load image: {image_path}")

    return preprocess_image(image, **kwargs)
