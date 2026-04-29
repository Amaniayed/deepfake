"""
Schémas Pydantic pour la validation des requêtes et réponses.
"""
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


# ─── Détection ────────────────────────────────────────────────────────────────

class DetectionResponse(BaseModel):
    id: int
    audio_id: str
    filename: str
    is_fake: bool
    confidence: float
    fake_score: float
    real_score: float
    label: str = ""          # ← ajouter cette ligne
    duration: float = 0.0
    processing_time: float = 0.0
    spectrogram_url: str = ""
    mfcc_url: str = ""

    class Config:
        from_attributes = True


# ─── Génération ───────────────────────────────────────────────────────────────

class GenerationRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, description="Texte à synthétiser")
    language: str = Field(default="fr", description="Langue (fr, en, ar...)")
    speaker_wav_path: Optional[str] = Field(None, description="Chemin audio de référence pour clone de voix")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


class GenerationResponse(BaseModel):
    id: Optional[int] = None
    gen_id: str
    text: str
    audio_url: str
    duration: float
    model_used: str
    created_at: Optional[datetime] = None

    class Config:
        from_attributes = True


# ─── Stats ────────────────────────────────────────────────────────────────────

class StatsResponse(BaseModel):
    total_analyses: int
    total_fakes_detected: int
    total_real_detected: int
    fake_percentage: float
    avg_confidence: float
    avg_processing_time: float
    total_generated: int
    model_accuracy: float = 0.94
    model_name: str = "CNN-LSTM Detector v1.0"
