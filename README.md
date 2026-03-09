# 🔍 Defect Detection AI — Metal Nut Quality Control

<p align="center">
  <strong>AI-powered system for automatic defect detection on metal nuts</strong><br>
  Built with YOLOv8 Classification, OpenCV, PyTorch, and FastAPI
</p>

---

## 📋 Description

This project is an **AI-based Quality Control system** that classifies metal nut images as **OK** (normal) or **DEFECT** (defective). The system can detect 4 types of defects:

| Defect Type | Description |
|:---:|:---|
| 🔧 **Bent** | Bent or deformed metal nut |
| 🎨 **Color** | Color defect or discoloration |
| 🔄 **Flip** | Flipped or incorrectly oriented metal nut |
| 📝 **Scratch** | Surface scratches |

## 🏗️ Architecture

```
Camera/Input Image → Image Preprocessing (OpenCV) → YOLOv8 Classification → OK / Defect
```

### Tech Stack
- **Model**: YOLOv8 Classification (Ultralytics)
- **Computer Vision**: OpenCV
- **Deep Learning**: PyTorch
- **API**: FastAPI + Uvicorn
- **Frontend**: HTML/CSS/JS (Dark Theme UI)

## 📁 Folder Structure

```
Defect Detection AI/
├── 📂 dataset/                 # MVTec dataset (original)
│   └── metal_nut/
├── 📂 data/                    # Prepared dataset (generated)
│   ├── train/
│   │   ├── ok/
│   │   └── defect/
│   └── val/
│       ├── ok/
│       └── defect/
├── 📂 src/                     # Source code
│   ├── config.py               # Project configuration
│   ├── preprocessing.py        # Image preprocessing (OpenCV)
│   ├── prepare_dataset.py      # Dataset conversion
│   ├── train.py                # Model training
│   ├── predict.py              # Inference/prediction
│   └── utils.py                # Utility functions
├── 📂 api/                     # FastAPI backend
│   ├── main.py                 # API server
│   ├── schemas.py              # Pydantic models
│   └── static/
│       └── index.html          # Web interface
├── 📂 models/                  # Trained models (generated)
├── 📂 runs/                    # Training logs (generated)
├── 📂 tests/                   # Test files
├── requirements.txt            # Python dependencies
├── run.py                      # Main entry point
├── .gitignore
└── README.md
```

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.9+
- GPU (recommended) or CPU

### 2. Install Dependencies

```bash
cd "Defect Detection AI"
pip install -r requirements.txt
```

### 3. Prepare Dataset

Convert MVTec dataset to YOLOv8 Classification format:

```bash
python run.py prepare
```

### 4. Train Model

```bash
# Full training (50 epochs)
python run.py train

# Quick training (for testing)
python run.py train --epochs 5
```

### 5. Start API Server

```bash
python run.py serve
```

Open your browser at **http://localhost:8000** → upload an image → view the prediction result.

### 6. One-Command Pipeline

```bash
# Prepare → Train → Serve (all-in-one)
python run.py all
```

## 🖥️ API Endpoints

| Method | Endpoint | Description |
|:---:|:---|:---|
| `GET` | `/` | Web interface |
| `GET` | `/health` | Health check |
| `POST` | `/predict` | Upload image → get prediction |
| `GET` | `/docs` | Swagger UI (auto-generated) |

### Example Request (Python)

```python
import requests

url = "http://localhost:8000/predict"
files = {"file": open("image.png", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

### Example Response

```json
{
  "success": true,
  "prediction": "defect",
  "confidence": 0.95,
  "is_defect": true,
  "probabilities": {
    "defect": 0.95,
    "ok": 0.05
  },
  "message": "❌ DEFECT DETECTED — Confidence: 95.0%"
}
```

## 🔧 CLI Commands

```bash
python run.py prepare            # Prepare dataset
python run.py train              # Train model
python run.py train --epochs 10  # Custom epochs
python run.py eval               # Evaluate model
python run.py predict image.png  # Predict single image
python run.py predict            # Run demo on test images
python run.py serve              # Start API server
python run.py all                # Full pipeline
```

## 📊 Dataset

This project uses the **MVTec Anomaly Detection Dataset — Metal Nut**.

🔗 **Download**: [https://www.mvtec.com/company/research/datasets/mvtec-ad](https://www.mvtec.com/company/research/datasets/mvtec-ad)

> Paul Bergmann, Michael Fauser, David Sattlegger, and Carsten Steger, *"A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection"*, IEEE CVPR, 2019

| Split | Class | Count |
|:---:|:---:|:---:|
| Train | Good | 220 |
| Test | Good | 22 |
| Test | Bent | 25 |
| Test | Color | 22 |
| Test | Flip | 23 |
| Test | Scratch | 23 |

## 📜 License

The dataset is licensed under [CC BY-NC-SA 4.0](http://creativecommons.org/licenses/by-nc-sa/4.0/) by MVTec Software GmbH.
