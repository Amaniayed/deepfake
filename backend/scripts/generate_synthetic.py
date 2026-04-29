"""
Script de génération du dataset synthétique de deepfakes.

Génère des fichiers audio synthétiques (fake) en utilisant:
1. Coqui TTS (XTTS v2) - clone de voix
2. SpeechT5 (HuggingFace)
3. Tacotron2 + WaveGlow

Les fakes sont sauvegardés dans data/synthetic/fake/
"""
import sys
import json
import time
import random
from pathlib import Path
from tqdm import tqdm
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import settings


# ── Textes de génération ──────────────────────────────────────────────────────

TEXTS_FR = [
    "Bonjour, je suis votre assistant virtuel. Comment puis-je vous aider aujourd'hui ?",
    "Le système de sécurité a détecté une anomalie dans votre compte bancaire.",
    "Votre colis sera livré demain entre neuf heures et midi.",
    "La réunion est reportée à vendredi prochain à quinze heures.",
    "Merci de confirmer votre identité en entrant votre code secret.",
    "Je vous contacte au sujet de votre demande de remboursement.",
    "Les marchés financiers sont en baisse ce matin suite aux nouvelles économiques.",
    "Votre rendez-vous médical est confirmé pour le vingt-trois du mois prochain.",
    "Le mot de passe temporaire que vous avez demandé est maintenant disponible.",
    "Nous vous informons que votre abonnement sera renouvelé automatiquement.",
]

TEXTS_EN = [
    "Hello, this is your virtual assistant. How can I help you today?",
    "Your bank account shows suspicious activity. Please verify immediately.",
    "The meeting has been rescheduled to Friday at three PM.",
    "Please confirm your identity by entering your secret code.",
    "Your package will be delivered tomorrow between nine and noon.",
    "I'm calling regarding your recent insurance claim submission.",
    "The financial markets are experiencing significant volatility today.",
    "Your medical appointment is confirmed for the twenty-third.",
    "We are pleased to inform you that your application has been approved.",
    "Please update your payment information to avoid service interruption.",
]


def generate_with_coqui(texts: list, output_dir: Path, voice_samples: list = None) -> list:
    """Générer des deepfakes avec Coqui TTS XTTS v2."""
    try:
        from TTS.api import TTS

        # Modèle multilingue avec clone de voix
        tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
        logger.info("✅ XTTS v2 chargé")
    except Exception as e:
        logger.error(f"XTTS v2 non disponible: {e}")
        return []

    metadata = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, text in enumerate(tqdm(texts, desc="Génération XTTS v2")):
        filename = f"xtts_fake_{i:04d}.wav"
        out_path = output_dir / filename

        try:
            lang = "fr" if any(c in text for c in "éèêàùç") else "en"

            if voice_samples:
                # Clone de voix avec audio de référence
                speaker_wav = random.choice(voice_samples)
                tts.tts_to_file(
                    text=text,
                    speaker_wav=str(speaker_wav),
                    language=lang,
                    file_path=str(out_path),
                )
                method = "voice_clone"
            else:
                tts.tts_to_file(text=text, language=lang, file_path=str(out_path))
                method = "standard"

            metadata.append({
                "path": str(out_path),
                "label": "fake",
                "method": f"xtts_v2_{method}",
                "text": text,
                "language": lang,
            })

        except Exception as e:
            logger.warning(f"Erreur génération {filename}: {e}")

    return metadata


def generate_with_speecht5(texts: list, output_dir: Path) -> list:
    """Générer des deepfakes avec SpeechT5 (HuggingFace)."""
    try:
        import torch
        import soundfile as sf
        from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan
        from datasets import load_dataset

        processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
        model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts")
        vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan")

        # Charger des embeddings de locuteurs variés
        embeddings_ds = load_dataset("Matthijs/cmu-arctic-xvectors", split="validation")
        speaker_ids = [7306, 7307, 7308, 7309, 7310]  # Différents locuteurs

        logger.info("✅ SpeechT5 chargé")
    except Exception as e:
        logger.error(f"SpeechT5 non disponible: {e}")
        return []

    metadata = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, text in enumerate(tqdm(texts, desc="Génération SpeechT5")):
        filename = f"speecht5_fake_{i:04d}.wav"
        out_path = output_dir / filename

        try:
            # Texte anglais seulement (SpeechT5 = EN)
            en_text = text if not any(c in text for c in "éèêàùç") else TEXTS_EN[i % len(TEXTS_EN)]

            inputs = processor(text=en_text, return_tensors="pt")
            speaker_idx = random.choice(speaker_ids)
            speaker_embedding = torch.tensor(
                embeddings_ds[speaker_idx]["xvector"]
            ).unsqueeze(0)

            with torch.no_grad():
                speech = model.generate_speech(
                    inputs["input_ids"],
                    speaker_embedding,
                    vocoder=vocoder,
                )

            sf.write(str(out_path), speech.numpy(), samplerate=16000)
            metadata.append({
                "path": str(out_path),
                "label": "fake",
                "method": "speecht5",
                "text": en_text,
                "language": "en",
                "speaker_idx": speaker_idx,
            })
        except Exception as e:
            logger.warning(f"Erreur {filename}: {e}")

    return metadata


def apply_audio_augmentation(audio_files: list) -> list:
    """
    Appliquer des augmentations audio pour diversifier le dataset.
    - Ajout de bruit
    - Changement de pitch
    - Changement de tempo
    - Filtres passe-bas/haut
    """
    try:
        import librosa
        import soundfile as sf
        import numpy as np
    except ImportError:
        logger.warning("librosa non disponible pour l'augmentation")
        return []

    augmented = []
    aug_dir = settings.SYNTHETIC_DIR / "fake_augmented"
    aug_dir.mkdir(parents=True, exist_ok=True)

    for audio_path in tqdm(audio_files[:50], desc="Augmentation"):
        try:
            y, sr = librosa.load(audio_path, sr=16000)

            # 1. Ajout de bruit blanc
            noisy = y + np.random.randn(len(y)) * 0.005
            sf.write(str(aug_dir / f"noisy_{Path(audio_path).name}"), noisy, sr)

            # 2. Pitch shift (+/- 2 demi-tons)
            shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=random.choice([-2, 2]))
            sf.write(str(aug_dir / f"pitched_{Path(audio_path).name}"), shifted, sr)

            # 3. Time stretch (±10%)
            rate = random.choice([0.9, 1.1])
            stretched = librosa.effects.time_stretch(y, rate=rate)
            sf.write(str(aug_dir / f"stretched_{Path(audio_path).name}"), stretched, sr)

            augmented.extend([
                {"path": str(aug_dir / f"noisy_{Path(audio_path).name}"), "label": "fake", "method": "augmented_noisy"},
                {"path": str(aug_dir / f"pitched_{Path(audio_path).name}"), "label": "fake", "method": "augmented_pitch"},
                {"path": str(aug_dir / f"stretched_{Path(audio_path).name}"), "label": "fake", "method": "augmented_stretch"},
            ])
        except Exception as e:
            logger.warning(f"Erreur augmentation {audio_path}: {e}")

    return augmented


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Génération dataset synthétique deepfakes")
    parser.add_argument("--method", choices=["xtts", "speecht5", "both"], default="both")
    parser.add_argument("--n-texts", type=int, default=50, help="Nombre de textes à générer")
    parser.add_argument("--voice-samples", type=str, help="Dossier avec des voix de référence (.wav)")
    parser.add_argument("--augment", action="store_true", help="Appliquer augmentations audio")
    args = parser.parse_args()

    output_fake = settings.SYNTHETIC_DIR / "fake"
    output_fake.mkdir(parents=True, exist_ok=True)

    # Construire liste de textes
    all_texts = (TEXTS_FR + TEXTS_EN) * ((args.n_texts // (len(TEXTS_FR) + len(TEXTS_EN))) + 1)
    texts = all_texts[:args.n_texts]

    # Voix de référence pour clone
    voice_samples = []
    if args.voice_samples:
        voice_dir = Path(args.voice_samples)
        voice_samples = list(voice_dir.glob("*.wav"))
        logger.info(f"🎤 {len(voice_samples)} voix de référence trouvées")

    all_metadata = []

    if args.method in ("xtts", "both"):
        meta = generate_with_coqui(texts[:args.n_texts//2], output_fake, voice_samples)
        all_metadata.extend(meta)

    if args.method in ("speecht5", "both"):
        meta = generate_with_speecht5(texts[args.n_texts//2:], output_fake)
        all_metadata.extend(meta)

    if args.augment and all_metadata:
        audio_paths = [m["path"] for m in all_metadata if Path(m["path"]).exists()]
        aug_meta = apply_audio_augmentation(audio_paths)
        all_metadata.extend(aug_meta)

    # Sauvegarder métadonnées
    meta_path = settings.SYNTHETIC_DIR / "metadata_fake.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(all_metadata, f, ensure_ascii=False, indent=2)

    logger.info(f"\n✅ Génération terminée:")
    logger.info(f"   Total fichiers fake: {len(all_metadata)}")
    logger.info(f"   Metadata: {meta_path}")


if __name__ == "__main__":
    main()
