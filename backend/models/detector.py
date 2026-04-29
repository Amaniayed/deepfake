"""
Modèle de détection de deepfakes audio.
Architecture: CNN (extraction spatiale) + LSTM (séquentielle) + Dense

Input: MFCC features [batch, time, n_mfcc]
Output: [real_prob, fake_prob]
"""
import os
from os import path
import numpy as np
from pathlib import Path
from typing import Optional
from loguru import logger

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch non disponible, utilisation du mode fallback")


class CNNLSTMDetector(nn.Module):
    """
    Architecture CNN-LSTM pour la détection de deepfakes audio.

    CNN: Capture les patterns locaux dans le spectrogramme MFCC
    LSTM: Modélise les dépendances temporelles
    Dense: Classification binaire (réel vs fake)
    """
    def __init__(self, n_mfcc: int = 40, n_classes: int = 2):
        super().__init__()

        # ── Bloc CNN ──────────────────────────────────────────────
        self.cnn = nn.Sequential(
            # Conv block 1
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Dropout2d(0.25),

            # Conv block 2
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Dropout2d(0.25),

            # Conv block 3
            nn.Conv2d(64, 128, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d((2, 1)),  # On préserve la dim temporelle
            nn.Dropout2d(0.3),
        )

        # Calcul de la taille après CNN
        self.cnn_out_features = 128 * (n_mfcc // 8)

        # ── Bloc LSTM ─────────────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size=self.cnn_out_features,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            dropout=0.3,
            bidirectional=True,
        )

        # ── Couches de classification ─────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(256 * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

        # Attention temporelle
        self.attention = nn.Linear(256 * 2, 1)

    def forward(self, x):
        """
        x: [batch, time, n_mfcc]
        """
        batch_size, time_steps, n_mfcc = x.shape

        # CNN expect [batch, channels, freq, time]
        x = x.permute(0, 2, 1).unsqueeze(1)

        # CNN features: [batch, 128, freq', time']
        x = self.cnn(x)

        # Reshape pour LSTM: [batch, time', 128*freq']
        batch, channels, freq, time = x.shape
        x = x.permute(0, 3, 1, 2).reshape(batch, time, -1)

        # LSTM: [batch, time', 512]
        lstm_out, _ = self.lstm(x)

        # Attention pooling
        attn_weights = F.softmax(self.attention(lstm_out), dim=1)
        context = (lstm_out * attn_weights).sum(dim=1)

        # Classification
        logits = self.classifier(context)
        return logits


class AudioDetector:
    """
    Wrapper de haut niveau pour le modèle de détection.
    Gère le chargement, l'inférence et les métadonnées.
    """
    def __init__(self, n_mfcc: int = 40):
        self.n_mfcc = n_mfcc
        self.model: Optional[CNNLSTMDetector] = None
        self.device = "cpu"
        self.is_loaded = False
        self.threshold = 0.5

    def build(self) -> "AudioDetector":
        """Construire le modèle (sans charger de poids)."""
        if not TORCH_AVAILABLE:
            return self
        self.model = CNNLSTMDetector(n_mfcc=self.n_mfcc)
        self.model.to(self.device)
        self.model.eval()
        self.is_loaded = True
        logger.info("✅ Modèle CNN-LSTM construit")
        return self

    def load(self, path: str):
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if self.model is None:
                self.build()
            # Support deux formats : state_dict direct ou checkpoint avec clé
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["model_state_dict"])
            else:
                self.model.load_state_dict(checkpoint)
            self.model.eval()
            self.is_loaded = True
            logger.info(f"✅ Modèle chargé depuis {path}")
        except FileNotFoundError:
            logger.warning(f"Poids non trouvés: {path} → Construction d'un modèle vierge")
            self.build()
        except Exception as e:
            logger.warning(f"Erreur chargement: {e} → Construction d'un modèle vierge")
            self.build()

    def save(self, path: str, epoch: int = 0, val_acc: float = 0.0):
        """Sauvegarder les poids."""
        if not TORCH_AVAILABLE or self.model is None:
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "epoch": epoch,
            "val_acc": val_acc,
            "n_mfcc": self.n_mfcc,
        }, path)
        logger.info(f"💾 Modèle sauvegardé: {path}")

    def predict(self, features: dict) -> dict:
        """
        Prédire si un audio est fake ou réel.

        features: dict avec clé 'mfcc' (array [time, n_mfcc])
        Returns: dict {is_fake, confidence, fake_score, real_score}
        """
        if not TORCH_AVAILABLE or self.model is None:
            return self._mock_predict(features)

        mfcc = features.get("mfcc")
        if mfcc is None:
            raise ValueError("Features MFCC manquantes")

        # Normalisation
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)

        # Padding/truncation à longueur fixe
        target_len = 128
        if mfcc.shape[0] < target_len:
            pad = np.zeros((target_len - mfcc.shape[0], mfcc.shape[1]))
            mfcc = np.vstack([mfcc, pad])
        else:
            mfcc = mfcc[:target_len]

        # Inférence
        with torch.no_grad():
            x = torch.FloatTensor(mfcc).unsqueeze(0).to(self.device)
            logits = self.model(x)
            probs = F.softmax(logits, dim=-1).cpu().numpy()[0]

        real_score, fake_score = float(probs[0]), float(probs[1])
        is_fake = fake_score > self.threshold

        return {
            "is_fake": is_fake,
            "fake_score": round(fake_score, 4),
            "real_score": round(real_score, 4),
            "confidence": round(max(fake_score, real_score), 4),
        }

    def _mock_predict(self, features: dict) -> dict:
        """Mode simulation sans PyTorch (pour tests/dev)."""
        import random
        fake_score = round(random.uniform(0.3, 0.95), 4)
        real_score = round(1 - fake_score, 4)
        return {
            "is_fake": fake_score > 0.5,
            "fake_score": fake_score,
            "real_score": real_score,
            "confidence": max(fake_score, real_score),
        }