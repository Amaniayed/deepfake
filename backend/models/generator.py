import uuid
import asyncio
from pathlib import Path
from loguru import logger
from config import settings


class AudioGenerator:
    def __init__(self):
        self.xtts = None
        self.edge_tts_available = False
        self._try_load_xtts()
        self._try_load_edge_tts()

    def _try_load_xtts(self):
        try:
            import torch

            # ── Patch PyTorch 2.6 : forcer weights_only=False ──────────────
            _original_torch_load = torch.load

            def _patched_load(f, *args, **kwargs):
                kwargs["weights_only"] = False
                return _original_torch_load(f, *args, **kwargs)

            torch.load = _patched_load

            # ── Ajouter tous les globals XTTS nécessaires ───────────────────
            try:
                import TTS.tts.configs.xtts_config as _xcfg
                import TTS.tts.models.xtts as _xmodel
                import TTS.config.shared_configs as _scfg

                torch.serialization.add_safe_globals([
                    _xcfg.XttsConfig,
                    _xmodel.XttsAudioConfig,
                    _xmodel.XttsArgs,
                    _scfg.BaseDatasetConfig,
                    _scfg.BaseAudioConfig,
                ])
            except Exception:
                pass  # Si déjà enregistrés ou inaccessibles

            # ── Charger XTTS v2 ─────────────────────────────────────────────
            from TTS.api import TTS
            logger.info("Chargement XTTS v2...")
            self.xtts = TTS(
                model_name="tts_models/multilingual/multi-dataset/xtts_v2",
                progress_bar=False,
                gpu=False,
            )

            # Restaurer torch.load original
            torch.load = _original_torch_load
            logger.info("XTTS v2 charge avec succes — clonage de voix actif")

        except Exception as e:
            logger.warning("XTTS non disponible: " + str(e))

    def _try_load_edge_tts(self):
        try:
            import edge_tts
            self.edge_tts_available = True
            logger.info("Edge TTS disponible (fallback)")
        except Exception as e:
            logger.warning("Edge TTS non disponible: " + str(e))

    async def generate(
        self,
        text: str,
        language: str = "fr",
        speaker_wav: str = None,
    ) -> dict:
        gen_id = str(uuid.uuid4())[:8]
        output_path = settings.SYNTHETIC_DIR / ("gen_" + gen_id + ".wav")

        # ── 1. XTTS avec clonage de voix ────────────────────────────────────
        if self.xtts is not None and speaker_wav and Path(speaker_wav).exists():
            try:
                logger.info("Generation XTTS avec clonage depuis: " + speaker_wav)
                loop = asyncio.get_event_loop()
                _text = text
                _sw = speaker_wav
                _lang = language
                _op = str(output_path)

                await loop.run_in_executor(
                    None,
                    lambda: self.xtts.tts_to_file(
                        text=_text,
                        speaker_wav=_sw,
                        language=_lang,
                        file_path=_op,
                    ),
                )
                duration = self._get_duration(output_path)
                logger.info("Clonage XTTS OK — duree: " + str(round(duration, 2)) + "s")
                return {
                    "gen_id": gen_id,
                    "audio_url": "/api/audio/" + output_path.name,
                    "duration": duration,
                    "model_used": "XTTS v2 (clonage de voix)",
                    "language": language,
                }
            except Exception as e:
                logger.error("XTTS clonage echoue: " + str(e))

        # ── 2. XTTS sans clonage (voix par défaut) ──────────────────────────
        if self.xtts is not None and not speaker_wav:
            try:
                logger.info("Generation XTTS voix par defaut")
                loop = asyncio.get_event_loop()
                _text = text
                _lang = language
                _op = str(output_path)

                speakers = getattr(self.xtts, "speakers", None) or []
                default_speaker = speakers[0] if speakers else None

                if default_speaker:
                    await loop.run_in_executor(
                        None,
                        lambda: self.xtts.tts_to_file(
                            text=_text,
                            speaker=default_speaker,
                            language=_lang,
                            file_path=_op,
                        ),
                    )
                else:
                    await loop.run_in_executor(
                        None,
                        lambda: self.xtts.tts_to_file(
                            text=_text,
                            language=_lang,
                            file_path=_op,
                        ),
                    )
                duration = self._get_duration(output_path)
                return {
                    "gen_id": gen_id,
                    "audio_url": "/api/audio/" + output_path.name,
                    "duration": duration,
                    "model_used": "XTTS v2 (voix par defaut)",
                    "language": language,
                }
            except Exception as e:
                logger.error("XTTS voix defaut echoue: " + str(e))

        # ── 3. Edge TTS (fallback Microsoft) ────────────────────────────────
        if self.edge_tts_available:
            try:
                voices = {
                    "fr": "fr-FR-DeniseNeural",
                    "en": "en-US-JennyNeural",
                    "es": "es-ES-ElviraNeural",
                    "de": "de-DE-KatjaNeural",
                    "ar": "ar-SA-ZariyahNeural",
                }
                voice = voices.get(language, "fr-FR-DeniseNeural")
                logger.info("Generation Edge TTS: " + voice)
                import edge_tts
                comm = edge_tts.Communicate(text, voice)
                await comm.save(str(output_path))
                duration = self._get_duration(output_path)
                return {
                    "gen_id": gen_id,
                    "audio_url": "/api/audio/" + output_path.name,
                    "duration": duration,
                    "model_used": "Edge TTS " + voice,
                    "language": language,
                }
            except Exception as e:
                logger.error("Edge TTS echoue: " + str(e))

        raise RuntimeError("Aucun modele TTS disponible")

    def _get_duration(self, path: Path) -> float:
        try:
            import soundfile as sf
            data, sr = sf.read(str(path))
            return round(len(data) / sr, 2)
        except Exception:
            return 0.0


generator = AudioGenerator()
DeepfakeGenerator = AudioGenerator