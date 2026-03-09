from __future__ import annotations
"""
Pydantic schemas for API request/response models.
"""
from pydantic import BaseModel, Field
from typing import Optional


class PredictionResponse(BaseModel):
    """Response model for defect prediction."""
    success: bool = Field(description="Whether prediction was successful")
    prediction: str = Field(description="Prediction class: 'ok' or 'defect'")
    confidence: float = Field(description="Confidence score (0-1)")
    is_defect: bool = Field(description="Whether defect was detected")
    probabilities: dict[str, float] = Field(description="Class probabilities")
    message: str = Field(description="Human-readable result message")


class ErrorResponse(BaseModel):
    """Response model for errors."""
    success: bool = False
    error: str = Field(description="Error message")
    detail: Optional[str] = Field(None, description="Error details")


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str = "healthy"
    model_loaded: bool = Field(description="Whether model is loaded")
    version: str = Field(description="API version")
