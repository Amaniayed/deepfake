"""
Traitement audio et extraction de features pour la détection.

Features extraites:
- MFCC (Mel-Frequency Cepstral Coefficients) — principal
- Mel-Spectrogram
- Chroma features
- Spectral features (centroid, rolloff, bandwidth)
- Pitch & energie
- LPC (Linear Predictive Coding)
"""
import numpy as np
from pathlib import Path
from typing import Optional
from loguru import logger

try:
    import librosa
    import soundfile as sf
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False
    logger.warning("librosa non disponible")


class AudioProcessor:
    """
    Traitement et extraction de features audio.
    """
    def __init__(
        self,
        sample_rate: int = 16000,
        n_mfcc: int = 40,
        n_mels: int = 128,
        n_fft: int = 2048,
        hop_length: int = 512,
        max_duration: float = 10.0,
    ):
        self.sr = sample_rate
        self.n_mfcc = n_mfcc
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.max_duration = max_duration
        self.max_samples = int(max_duration * sample_rate)

    def load_audio(self, path: str) -> tuple[np.ndarray, float]:
        """
        Charger et normaliser un fichier audio.
        Returns: (signal, duration_seconds)
        """
        if not LIBROSA_AVAILABLE:
            raise RuntimeError("librosa requis pour le traitement audio")

        y, sr = librosa.load(path, sr=self.sr, mono=True)
        duration = len(y) / self.sr

        # Tronquer si trop long
        if len(y) > self.max_samples:
            y = y[:self.max_samples]
            duration = self.max_duration

        # Normalisation amplitude [-1, 1]
        if np.max(np.abs(y)) > 0:
            y = y / np.max(np.abs(y))

        return y, duration

    def extract_features(self, path: str) -> dict:
        """
        Extraire toutes les features d'un fichier audio.
        Returns: dict complet avec mfcc, mel, spectral, stats...
        """
        if not LIBROSA_AVAILABLE:
            return self._mock_features()

        try:
            y, duration = self.load_audio(path)

            # ── MFCC ──────────────────────────────────────────────
            mfcc = librosa.feature.mfcc(
                y=y, sr=self.sr,
                n_mfcc=self.n_mfcc,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
            )
            # Delta MFCC (vitesse de variation)
            delta_mfcc = librosa.feature.delta(mfcc)
            delta2_mfcc = librosa.feature.delta(mfcc, order=2)

            # Combine: [n_mfcc*3, time] → transposé → [time, n_features]
            mfcc_combined = np.vstack([mfcc, delta_mfcc, delta2_mfcc]).T

            # ── Mel-Spectrogram ───────────────────────────────────
            mel_spec = librosa.feature.melspectrogram(
                y=y, sr=self.sr,
                n_mels=self.n_mels,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
            )
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

            # ── Spectral Features ─────────────────────────────────
            spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=self.sr)
            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=self.sr)
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=self.sr)
            spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=self.sr)
            zero_crossing = librosa.feature.zero_crossing_rate(y)

            # ── Pitch (F0) ────────────────────────────────────────
            f0, voiced_flag, voiced_probs = librosa.pyin(
                y, fmin=80, fmax=400, sr=self.sr,
                frame_length=self.n_fft,
            )
            f0_clean = f0[~np.isnan(f0)] if f0 is not None else np.array([0.0])

            # ── Chroma ───────────────────────────────────────────
            chroma = librosa.feature.chroma_stft(y=y, sr=self.sr)

            # ── Statistiques résumées (pour logging) ──────────────
            feature_stats = {
                "mfcc_mean": float(mfcc.mean()),
                "mfcc_std": float(mfcc.std()),
                "spectral_centroid_mean": float(spectral_centroid.mean()),
                "f0_mean": float(f0_clean.mean()) if len(f0_clean) > 0 else 0.0,
                "f0_std": float(f0_clean.std()) if len(f0_clean) > 1 else 0.0,
                "zcr_mean": float(zero_crossing.mean()),
                "energy": float(np.sum(y ** 2)),
            }

            return {
                "mfcc": mfcc_combined[:, :self.n_mfcc],  # [time, n_mfcc] pour le modèle
                "mfcc_full": mfcc,
                "mel_spectrogram": mel_spec_db,
                "spectral_centroid": spectral_centroid,
                "spectral_rolloff": spectral_rolloff,
                "spectral_bandwidth": spectral_bandwidth,
                "spectral_contrast": spectral_contrast,
                "zero_crossing": zero_crossing,
                "chroma": chroma,
                "f0": f0,
                "duration": duration,
                "sample_rate": self.sr,
                "feature_stats": feature_stats,
            }

        except Exception as e:
            logger.error(f"Erreur extraction features: {e}")
            raise

    def save_spectrogram(self, features: dict, output_path: str):
        """Sauvegarder le spectrogramme en image PNG."""
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use("Agg")

            fig, axes = plt.subplots(2, 1, figsize=(10, 6))
            fig.patch.set_facecolor('#0f172a')

            # Mel-spectrogram
            if "mel_spectrogram" in features:
                axes[0].imshow(
                    features["mel_spectrogram"],
                    aspect="auto",
                    origin="lower",
                    cmap="magma",
                )
                axes[0].set_title("Mel-Spectrogram", color="white")
                axes[0].set_facecolor('#1e293b')
                axes[0].tick_params(colors='white')

            # MFCC
            if "mfcc_full" in features:
                axes[1].imshow(
                    features["mfcc_full"],
                    aspect="auto",
                    origin="lower",
                    cmap="coolwarm",
                )
                axes[1].set_title("MFCC Coefficients", color="white")
                axes[1].set_facecolor('#1e293b')
                axes[1].tick_params(colors='white')

            plt.tight_layout()
            plt.savefig(output_path, dpi=100, bbox_inches='tight',
                       facecolor='#0f172a')
            plt.close()
        except Exception as e:
            logger.warning(f"Impossible de sauvegarder le spectrogramme: {e}")

    def _mock_features(self) -> dict:
        """Features simulées pour les tests sans librosa."""
        time_steps = 128
        return {
            "mfcc": np.random.randn(time_steps, self.n_mfcc).astype(np.float32),
            "mel_spectrogram": np.random.randn(self.n_mels, time_steps).astype(np.float32),
            "duration": 3.0,
            "sample_rate": self.sr,
            "feature_stats": {
                "mfcc_mean": 0.0,
                "mfcc_std": 1.0,
                "spectral_centroid_mean": 2000.0,
                "f0_mean": 150.0,
                "f0_std": 20.0,
                "zcr_mean": 0.1,
                "energy": 1.0,
            },
        }
