import uuid
import time
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, BackgroundTasks, Request

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.ext.asyncio import AsyncSession
from pydantic import BaseModel
from loguru import logger
import aiofiles

from config import settings
from api.database import engine, Base, get_db
from api import schemas, crud
from models.detector import AudioDetector
from models.generator import generator as audio_generator
from utils.audio_processor import AudioProcessor


# ─── Lifespan ────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Démarrage du serveur Deepfake Audio Detector")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    app.state.detector = AudioDetector()
    app.state.detector.load(settings.DETECTOR_MODEL_PATH)
    app.state.generator = audio_generator
    app.state.audio_processor = AudioProcessor()
    logger.info("✅ Modèles chargés avec succès")
    yield
    logger.info("👋 Arrêt du serveur")


# ─── Application ─────────────────────────────────────────────────────────────

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="API de détection et génération de deepfakes audio",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Health ───────────────────────────────────────────────────────────────────

@app.get("/api/health", tags=["system"])
async def health_check():
    return {
        "status": "ok",
        "version": settings.APP_VERSION,
        "model_loaded": hasattr(app.state, "detector"),
    }


# ─── Détection ────────────────────────────────────────────────────────────────

@app.post("/api/detect", response_model=schemas.DetectionResponse, tags=["detection"])
async def detect_audio(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: AsyncSession = Depends(get_db),
):
    allowed_types = {"audio/wav", "audio/mpeg", "audio/flac", "audio/ogg", "audio/x-wav"}
    if file.content_type not in allowed_types:
        raise HTTPException(400, f"Format non supporté: {file.content_type}")

    content = await file.read()
    if len(content) > settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        raise HTTPException(413, "Fichier trop grand")

    audio_id = str(uuid.uuid4())
    save_path = settings.UPLOAD_DIR / f"{audio_id}_{file.filename}"
    async with aiofiles.open(save_path, "wb") as f:
        await f.write(content)

    try:
        t0 = time.time()
        processor = app.state.audio_processor
        features = processor.extract_features(str(save_path))
        detector = app.state.detector
        result = detector.predict(features)
        elapsed = round(time.time() - t0, 3)

        record = await crud.create_analysis(db, {
            "audio_id": audio_id,
            "filename": file.filename,
            "is_fake": result["is_fake"],
            "confidence": result["confidence"],
            "fake_score": result["fake_score"],
            "real_score": result["real_score"],
            "duration": features.get("duration", 0),
            "processing_time": elapsed,
            "features": str(features.get("feature_stats", {})),
        })

        return schemas.DetectionResponse(
          id=record.id,
             audio_id=audio_id,
             filename=file.filename,
             is_fake=result["is_fake"],
             confidence=result["confidence"],
             fake_score=result["fake_score"],
             real_score=result["real_score"],
             label="🔴 DEEPFAKE DÉTECTÉ" if result["is_fake"] else "🟢 AUDIO AUTHENTIQUE",  # ← cette ligne
             duration=features.get("duration", 0),
             processing_time=elapsed,
             spectrogram_url=f"/api/spectrogram/{audio_id}",
             mfcc_url=f"/api/mfcc/{audio_id}",
)
    except Exception as e:
        logger.error(f"Erreur détection: {e}")
        raise HTTPException(500, f"Erreur lors de l'analyse: {str(e)}")


# ─── Génération ───────────────────────────────────────────────────────────────

class GenerateRequest(BaseModel):
    text: str
    language: str = "fr"
    speed: float = 1.0


@app.post("/api/generate", tags=["generation"])
async def generate_audio(request: Request):
    content_type = request.headers.get("content-type", "")
    
    if "multipart/form-data" in content_type:
        # Frontend envoie multipart avec fichier vocal
        form = await request.form()
        text = form.get("text", "")
        language = form.get("language", "fr")
        voice_sample = form.get("voice_sample")
        
        speaker_wav_path = None
        if voice_sample and hasattr(voice_sample, "filename") and voice_sample.filename:
            ext = voice_sample.filename.split(".")[-1].lower()
            raw_path = settings.UPLOAD_DIR / f"voice_{uuid.uuid4().hex[:8]}.{ext}"
            content = await voice_sample.read()
            with open(raw_path, "wb") as f:
                f.write(content)
            
            # Convertir en WAV si nécessaire
            if ext != "wav":
                try:
                    from pydub import AudioSegment
                    wav_path = settings.UPLOAD_DIR / f"voice_{uuid.uuid4().hex[:8]}.wav"
                    audio = AudioSegment.from_file(str(raw_path))
                    audio.export(str(wav_path), format="wav")
                    speaker_wav_path = str(wav_path)
                except Exception as e:
                    logger.warning(f"Conversion échouée: {e}")
                    speaker_wav_path = str(raw_path)
            else:
                speaker_wav_path = str(raw_path)
    else:
        # Frontend envoie JSON
        body = await request.json()
        text = body.get("text", "")
        language = body.get("language", "fr")
        speaker_wav_path = None

    if not text:
        raise HTTPException(400, "Texte manquant")

    try:
        result = await audio_generator.generate(
            text=text,
            language=language,
            speaker_wav=speaker_wav_path,
        )
        return result
    except Exception as e:
        logger.error(f"Erreur génération: {e}")
        raise HTTPException(500, f"Erreur génération: {str(e)}")


@app.post("/api/generate-with-voice", tags=["generation"])
async def generate_with_voice(
    text: str = File(...),
    language: str = File("fr"),
    voice_sample: UploadFile = File(None),
):
    speaker_wav_path = None
    if voice_sample and voice_sample.filename:
        sample_path = settings.UPLOAD_DIR / f"voice_{uuid.uuid4().hex[:8]}.wav"
        content = await voice_sample.read()
        with open(sample_path, "wb") as f:
            f.write(content)
        speaker_wav_path = str(sample_path)

    try:
        result = await audio_generator.generate(
            text=text,
            language=language,
            speaker_wav=speaker_wav_path,
        )
        return result
    except Exception as e:
        logger.error(f"Erreur génération avec voix: {e}")
        raise HTTPException(500, f"Erreur: {str(e)}")


# ─── Audio Files ──────────────────────────────────────────────────────────────

@app.get("/api/audio/{filename}", tags=["files"])
async def serve_audio(filename: str):
    file_path = settings.SYNTHETIC_DIR / filename
    if not file_path.exists():
        file_path = settings.UPLOAD_DIR / filename
    if not file_path.exists():
        raise HTTPException(404, "Fichier audio introuvable")
    return FileResponse(str(file_path), media_type="audio/wav")


# ─── Historique & Stats ───────────────────────────────────────────────────────

@app.get("/api/history", response_model=list[schemas.DetectionResponse], tags=["data"])
async def get_history(
    limit: int = 20,
    offset: int = 0,
    db: AsyncSession = Depends(get_db),
):
    return await crud.get_analyses(db, limit=limit, offset=offset)


@app.get("/api/stats", response_model=schemas.StatsResponse, tags=["data"])
async def get_stats(db: AsyncSession = Depends(get_db)):
    return await crud.get_stats(db)


# ─── Spectrogramme ───────────────────────────────────────────────────────────

@app.get("/api/spectrogram/{audio_id}", tags=["files"])
async def get_spectrogram(audio_id: str):
    path = settings.UPLOAD_DIR / f"spec_{audio_id}.png"
    if not path.exists():
        raise HTTPException(404, "Spectrogramme non trouvé")
    return FileResponse(str(path), media_type="image/png")