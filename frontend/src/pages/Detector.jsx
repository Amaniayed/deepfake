import { useState, useCallback, useRef, useEffect } from "react";
import { useDropzone } from "react-dropzone";
import { motion, AnimatePresence } from "framer-motion";
import { Shield, Upload, AlertTriangle, CheckCircle, Loader2, AudioLines, Info } from "lucide-react";
import toast from "react-hot-toast";
import { analyzeAudio } from "../utils/api";

// ── Composant score circulaire ────────────────────────────────────────────────

function ScoreCircle({ score, isFake }) {
  const radius = 52;
  const circ = 2 * Math.PI * radius;
  const offset = circ - (score / 100) * circ;
  const color = isFake ? "#ef4444" : "#10b981";

  return (
    <div className="relative w-36 h-36 mx-auto">
      <svg className="w-36 h-36 -rotate-90" viewBox="0 0 128 128">
        <circle cx="64" cy="64" r={radius} fill="none" stroke="#1e293b" strokeWidth="10" />
        <circle
          cx="64" cy="64" r={radius} fill="none"
          stroke={color} strokeWidth="10"
          strokeDasharray={circ}
          strokeDashoffset={offset}
          strokeLinecap="round"
          style={{ transition: "stroke-dashoffset 1s ease-out" }}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="text-3xl font-bold" style={{ color }}>{Math.round(score)}%</span>
        <span className="text-xs text-slate-400 mt-0.5">{isFake ? "Fake" : "Réel"}</span>
      </div>
    </div>
  );
}

// ── Barre de feature ──────────────────────────────────────────────────────────

function FeatureBar({ label, value, max, color = "violet" }) {
  const colors = {
    violet: "bg-violet-500",
    cyan: "bg-cyan-500",
    amber: "bg-amber-500",
    rose: "bg-rose-500",
  };
  const pct = Math.min((value / max) * 100, 100);
  return (
    <div>
      <div className="flex justify-between text-xs text-slate-400 mb-1">
        <span>{label}</span>
        <span className="font-mono">{typeof value === "number" ? value.toFixed(2) : value}</span>
      </div>
      <div className="h-1.5 bg-slate-800 rounded-full overflow-hidden">
        <motion.div
          initial={{ width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.8, delay: 0.2 }}
          className={`h-full rounded-full ${colors[color]}`}
        />
      </div>
    </div>
  );
}

// ── Page principale ───────────────────────────────────────────────────────────

export default function Detector() {
  const [file, setFile] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [result, setResult] = useState(null);
  const [audioUrl, setAudioUrl] = useState(null);
  const audioRef = useRef(null);

  const onDrop = useCallback((accepted) => {
    if (accepted.length > 0) {
      const f = accepted[0];
      setFile(f);
      setResult(null);
      setAudioUrl(URL.createObjectURL(f));
      toast.success(`Fichier chargé: ${f.name}`);
    }
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { "audio/*": [".wav", ".mp3", ".flac", ".ogg", ".m4a"] },
    maxFiles: 1,
    maxSize: 50 * 1024 * 1024,
  });

  const handleAnalyze = async () => {
    if (!file) return;
    setAnalyzing(true);
    setResult(null);

    try {
      const data = await analyzeAudio(file);
      setResult(data);
      if (data.is_fake) {
        toast.error("⚠️ Deepfake détecté !", { duration: 4000 });
      } else {
        toast.success("✅ Audio authentique", { duration: 3000 });
      }
    } catch (err) {
      toast.error(`Erreur: ${err.message}`);
    } finally {
      setAnalyzing(false);
    }
  };

  return (
    <div className="p-8 max-w-5xl mx-auto">
      {/* Header */}
      <div className="mb-8">
        <div className="flex items-center gap-3 mb-2">
          <div className="w-10 h-10 rounded-xl bg-violet-600/20 border border-violet-500/30 flex items-center justify-center">
            <Shield size={20} className="text-violet-400" />
          </div>
          <h1 className="text-2xl font-bold text-white">Détecteur de Deepfakes</h1>
        </div>
        <p className="text-slate-400 ml-13">
          Analysez un fichier audio pour détecter s'il est généré par IA (CNN-LSTM + analyse MFCC)
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Zone upload */}
        <div className="space-y-4">
          {/* Dropzone */}
          <div
            {...getRootProps()}
            className={`
              relative border-2 border-dashed rounded-2xl p-10 text-center cursor-pointer transition-all duration-200
              ${isDragActive
                ? "border-violet-500 bg-violet-500/10"
                : "border-slate-700 hover:border-slate-500 bg-slate-900/50"
              }
            `}
          >
            <input {...getInputProps()} />
            <div className="flex flex-col items-center gap-3">
              <div className={`w-16 h-16 rounded-2xl flex items-center justify-center transition-colors
                ${isDragActive ? "bg-violet-600/30" : "bg-slate-800"}`}>
                <Upload size={28} className={isDragActive ? "text-violet-400" : "text-slate-400"} />
              </div>
              {isDragActive ? (
                <p className="text-violet-400 font-medium">Déposez le fichier...</p>
              ) : (
                <>
                  <p className="text-white font-medium">Glissez un fichier audio</p>
                  <p className="text-slate-500 text-sm">WAV, MP3, FLAC, OGG · max 50MB</p>
                </>
              )}
            </div>
          </div>

          {/* Fichier sélectionné */}
          {file && (
            <motion.div
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              className="bg-slate-900 border border-slate-700 rounded-xl p-4"
            >
              <div className="flex items-center gap-3 mb-3">
                <div className="w-8 h-8 rounded-lg bg-cyan-600/20 flex items-center justify-center">
                  <AudioLines size={16} className="text-cyan-400" />
                </div>
                <div className="flex-1 min-w-0">
                  <p className="text-white text-sm font-medium truncate">{file.name}</p>
                  <p className="text-slate-500 text-xs">{(file.size / 1024 / 1024).toFixed(2)} MB</p>
                </div>
              </div>

              {audioUrl && (
                <audio ref={audioRef} controls src={audioUrl} className="w-full h-10"
                  style={{ colorScheme: "dark" }} />
              )}
            </motion.div>
          )}

          {/* Bouton analyse */}
          <button
            onClick={handleAnalyze}
            disabled={!file || analyzing}
            className={`
              w-full py-4 rounded-xl font-semibold text-sm transition-all duration-200 flex items-center justify-center gap-2
              ${!file || analyzing
                ? "bg-slate-800 text-slate-500 cursor-not-allowed"
                : "bg-violet-600 hover:bg-violet-500 text-white shadow-lg shadow-violet-500/25"
              }
            `}
          >
            {analyzing ? (
              <>
                <Loader2 size={18} className="animate-spin" />
                Analyse en cours...
              </>
            ) : (
              <>
                <Shield size={18} />
                Analyser l'audio
              </>
            )}
          </button>

          {/* Info */}
          <div className="bg-slate-900/50 border border-slate-700/50 rounded-xl p-4">
            <div className="flex items-start gap-2">
              <Info size={16} className="text-slate-400 mt-0.5 flex-shrink-0" />
              <div>
                <p className="text-slate-300 text-xs font-medium mb-1">Comment ça fonctionne ?</p>
                <p className="text-slate-500 text-xs leading-relaxed">
                  Le modèle extrait 40 coefficients MFCC + delta, puis un CNN-LSTM analyse
                  les patterns fréquentiels et temporels caractéristiques des voix synthétiques.
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* Résultats */}
        <AnimatePresence>
          {result ? (
            <motion.div
              key="result"
              initial={{ opacity: 0, x: 20 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: -20 }}
              className="space-y-4"
            >
              {/* Verdict */}
              <div className={`
                rounded-2xl p-6 border text-center
                ${result.is_fake
                  ? "bg-red-500/10 border-red-500/30"
                  : "bg-emerald-500/10 border-emerald-500/30"
                }
              `}>
                <div className="flex justify-center mb-2">
                  {result.is_fake
                    ? <AlertTriangle size={32} className="text-red-400" />
                    : <CheckCircle size={32} className="text-emerald-400" />
                  }
                </div>
                <p className={`text-xl font-bold mb-1 ${result.is_fake ? "text-red-400" : "text-emerald-400"}`}>
                  {result.label}
                </p>
                <p className="text-slate-400 text-sm">
                  Confiance: {(result.confidence * 100).toFixed(1)}%
                </p>
              </div>

              {/* Score circulaire */}
              <div className="bg-slate-900 border border-slate-700 rounded-2xl p-6">
                <ScoreCircle
                  score={result.fake_score * 100}
                  isFake={result.is_fake}
                />
                <div className="grid grid-cols-2 gap-3 mt-4">
                  <div className="bg-slate-800 rounded-xl p-3 text-center">
                    <p className="text-red-400 text-lg font-bold">{(result.fake_score * 100).toFixed(1)}%</p>
                    <p className="text-slate-500 text-xs">Score Fake</p>
                  </div>
                  <div className="bg-slate-800 rounded-xl p-3 text-center">
                    <p className="text-emerald-400 text-lg font-bold">{(result.real_score * 100).toFixed(1)}%</p>
                    <p className="text-slate-500 text-xs">Score Réel</p>
                  </div>
                </div>
              </div>

              {/* Détails */}
              <div className="bg-slate-900 border border-slate-700 rounded-2xl p-5">
                <h3 className="text-white font-medium text-sm mb-4">Détails de l'analyse</h3>
                <div className="space-y-3">
                  <FeatureBar label="Score deepfake" value={result.fake_score * 100} max={100} color="rose" />
                  <FeatureBar label="Confiance" value={result.confidence * 100} max={100} color="violet" />
                  <FeatureBar label="Durée audio (s)" value={result.duration || 0} max={10} color="cyan" />
                  <FeatureBar label="Temps traitement (s)" value={result.processing_time || 0} max={5} color="amber" />
                </div>
              </div>
            </motion.div>
          ) : (
            <motion.div
              key="empty"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className="flex items-center justify-center h-full min-h-64 bg-slate-900/30 border border-slate-800 rounded-2xl"
            >
              <div className="text-center">
                <div className="w-16 h-16 rounded-2xl bg-slate-800 flex items-center justify-center mx-auto mb-3">
                  <Shield size={28} className="text-slate-600" />
                </div>
                <p className="text-slate-500 text-sm">Les résultats s'afficheront ici</p>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}
