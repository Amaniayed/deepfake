from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    APP_NAME: str = "Deepfake Audio Detector"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    SECRET_KEY: str = "dev-secret-key"
    ALLOWED_ORIGINS: list[str] = ["http://localhost:5173", "http://localhost:3000"]
    DATABASE_URL: str = "sqlite+aiosqlite:///./data/db/deepfake.db"
    UPLOAD_DIR: Path = BASE_DIR / "data" / "uploads"
    MODEL_DIR: Path = BASE_DIR / "models" / "saved"
    DATASET_DIR: Path = BASE_DIR / "data" / "datasets"
    SYNTHETIC_DIR: Path = BASE_DIR / "data" / "synthetic"
    DETECTOR_MODEL_PATH: str = "models/saved/detector_cnn_lstm.pt"
    SAMPLE_RATE: int = 16000
    N_MFCC: int = 40
    N_MELS: int = 128
    HOP_LENGTH: int = 512
    N_FFT: int = 2048
    MAX_AUDIO_DURATION: float = 10.0
    ENABLE_GPU: bool = False
    MAX_UPLOAD_SIZE_MB: int = 50

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=True,
        extra="ignore"
    )


settings = Settings()

for path in [
    settings.UPLOAD_DIR,
    settings.MODEL_DIR,
    settings.DATASET_DIR,
    settings.SYNTHETIC_DIR,
    BASE_DIR / "data" / "db",
]:
    path.mkdir(parents=True, exist_ok=True)