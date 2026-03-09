"""
FastAPI application for Defect Detection AI.
Provides REST API and web interface for metal nut defect detection.
"""
import sys
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import API_TITLE, API_DESCRIPTION, API_VERSION, API_HOST, API_PORT, MODELS_DIR
from src.predict import DefectDetector
from api.schemas import PredictionResponse, ErrorResponse, HealthResponse


# Global detector instance
detector = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    global detector
    model_path = MODELS_DIR / "best.pt"
    if model_path.exists():
        try:
            detector = DefectDetector(str(model_path))
            print(f"✅ Model loaded successfully from {model_path}")
        except Exception as e:
            print(f"⚠️  Failed to load model: {e}")
            detector = None
    else:
        print(f"⚠️  No model found at {model_path}")
        print("   Train a model first: python -m src.train")
        detector = None
    yield
    detector = None


# Create FastAPI app
app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main web interface."""
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return HTMLResponse(content="<h1>Defect Detection AI</h1><p>Web interface not found.</p>")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if detector else "model_not_loaded",
        model_loaded=detector is not None,
        version=API_VERSION,
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    """Predict defect on uploaded image.

    Upload a metal nut image to get defect classification result.
    """
    if detector is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train a model first: python -m src.train"
        )

    # Validate file type
    allowed_types = {"image/png", "image/jpeg", "image/jpg", "image/bmp", "image/webp"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Allowed: {', '.join(allowed_types)}"
        )

    try:
        # Read image bytes
        image_bytes = await file.read()
        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded")

        # Run prediction
        result = detector.predict_from_bytes(image_bytes)

        # Build response
        emoji = "❌ DEFECT DETECTED" if result["is_defect"] else "✅ NO DEFECT"
        message = (
            f"{emoji} — Confidence: {result['confidence']:.1%}"
        )

        return PredictionResponse(
            success=True,
            prediction=result["class"],
            confidence=result["confidence"],
            is_defect=result["is_defect"],
            probabilities=result["all_probs"],
            message=message,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=API_HOST,
        port=API_PORT,
        reload=True,
    )
