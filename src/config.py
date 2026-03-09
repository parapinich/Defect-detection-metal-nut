"""
Configuration module for Defect Detection AI.
Centralized settings for paths, training, and API.
"""
import os
from pathlib import Path

# ============================================================
# PATH CONFIGURATION
# ============================================================
# Root project directory
ROOT_DIR = Path(__file__).resolve().parent.parent

# Dataset paths (original MVTec)
DATASET_DIR = ROOT_DIR / "dataset" / "metal_nut"
DATASET_TRAIN_DIR = DATASET_DIR / "train"
DATASET_TEST_DIR = DATASET_DIR / "test"
DATASET_GROUND_TRUTH_DIR = DATASET_DIR / "ground_truth"

# Prepared dataset for YOLOv8 classification
DATA_DIR = ROOT_DIR / "data"
DATA_TRAIN_DIR = DATA_DIR / "train"
DATA_VAL_DIR = DATA_DIR / "val"

# Model output
MODELS_DIR = ROOT_DIR / "models"
RUNS_DIR = ROOT_DIR / "runs"

# ============================================================
# TRAINING CONFIGURATION
# ============================================================
# YOLOv8 Classification
MODEL_NAME = "yolov8n-cls.pt"  # Nano classification model (fastest)
IMAGE_SIZE = 224               # Input image size
BATCH_SIZE = 16                # Training batch size
EPOCHS = 50                    # Number of training epochs
LEARNING_RATE = 0.001          # Initial learning rate
PATIENCE = 10                  # Early stopping patience

# Class labels
CLASS_NAMES = ["defect", "ok"]  # Alphabetical order (YOLOv8 default)
DEFECT_TYPES = ["bent", "color", "flip", "scratch"]

# ============================================================
# PREPROCESSING CONFIGURATION
# ============================================================
PREPROCESS_SIZE = (224, 224)    # Resize target
CLAHE_CLIP_LIMIT = 2.0         # CLAHE clip limit
CLAHE_GRID_SIZE = (8, 8)       # CLAHE tile grid size

# ============================================================
# API CONFIGURATION
# ============================================================
API_HOST = "0.0.0.0"
API_PORT = 8000
API_TITLE = "Defect Detection AI"
API_DESCRIPTION = "API for detecting defects on metal nuts"
API_VERSION = "1.0.0"

# Confidence threshold for defect classification
CONFIDENCE_THRESHOLD = 0.5

# ============================================================
# ENSURE DIRECTORIES EXIST
# ============================================================
def ensure_dirs():
    """Create necessary directories if they don't exist."""
    for d in [DATA_TRAIN_DIR / "ok", DATA_TRAIN_DIR / "defect",
              DATA_VAL_DIR / "ok", DATA_VAL_DIR / "defect",
              MODELS_DIR, RUNS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
