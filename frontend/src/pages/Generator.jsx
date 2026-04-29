import { useState, useCallback } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Mic, Upload, Download, Loader2, Globe, AudioLines, X, CheckCircle } from "lucide-react";
import toast from "react-hot-toast";
import { useDropzone } from "react-dropzone";
import axios from "axios";

const LANGUAGES = [
  { code: "fr", label: "Français 🇫🇷" },
  { code: "en", label: "English 🇬🇧" },
  { code: "es", label: "Español 🇪🇸" },
  { code: "de", label: "Deutsch 🇩🇪" },
  { code: "ar", label: "العربية 🇸🇦" },
];

const EXAMPLES = {
  fr: [
    "Bonjour, je suis votre assistant virtuel. Comment puis-je vous aider aujourd'hui ?",
    "Votre colis sera livré demain matin entre 9h et 12h.",
    "Le système a détecté une activité inhabituelle sur votre compte.",
  ],
  en: [
    "Hello, this is an automated message from your bank regarding your account.",
    "Your package will be delivered tomorrow between 9 AM and noon.",
    "We have detected unusual activity on your account. Please verify your identity.",
  ],
};

export default function Generator() {
  const [text, setText] = useState("");
  const [language, setLanguage] = useState("fr");
  const [voiceSample, setVoiceSample] = useState(null);
  const [generating, setGenerating] = useState(false);
  const [result, setResult] = useState(null);

  const onDrop = useCallback((accepted) => {
    if (accepted[0]) {
      setVoiceSample(accepted[0]);
      toast.success(`Voix chargée : ${accepted[0].name}`);
    }
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { "audio/*": [".wav", ".mp3", ".ogg", ".m4a", ".flac"] },
    maxFiles: 1,
  });

  const handleGenerate = async () => {
    if (!text.trim()) {
      toast.error("Entrez un texte à synthétiser");
      return;
    }
    setGenerating(true);
    try {
      const formData = new FormData();
      formData.append("text", text);
      formData.append("language", language);
      if (voiceSample) {
        formData.append("voice_sample", voiceSample);
      }

      const { data } = await axios.post("/api/generate", formData, {
        headers: { "Content-Type": "multipart/form-data" },
        timeout: 120000,
      });

      setResult(data);
      toast.success("Audio généré avec succès !");
    } catch (err) {
      toast.error(err.response?.data?.detail || "Erreur lors de la génération");
    } finally {
      setGenerating(false);
    }
  };

  const examples = EXAMPLES[language] || EXAMPLES.fr;

  return (
    <div className="p-8 max-w-5xl mx-auto">
      {/* Header */}
      <div className="mb-8">
        <div className="flex items-center gap-3 mb-2">
          <div className="w-10 h-10 rounded-xl bg-cyan-600/20 border border-cyan-500/30 flex items-center justify-center">
            <Mic size={20} className="text-cyan-400" />
          </div>
          <h1 className="text-2xl font-bold text-white">Générateur de Deepfakes Audio</h1>
        </div>
        <p className="text-slate-400">
          Clonez une voix en uploadant un échantillon audio, puis synthétisez n'importe quel texte
        </p>
      </div>

      {/* Warning */}
      <div className="bg-amber-500/10 border border-amber-500/30 rounded-2xl p-4 mb-6 flex items-start gap-3">
        <span className="text-amber-400 text-xl">⚠️</span>
        <div>
          <p className="text-amber-400 font-medium text-sm">Usage éducatif et recherche uniquement</p>
          <p className="text-slate-400 text-xs mt-0.5">
            Ce générateur sert à créer des données d'entraînement pour le détecteur de deepfakes.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Left column — inputs */}
        <div className="space-y-5">

          {/* Voice sample upload */}
          <div>
            <label className="block text-slate-300 text-sm font-medium mb-2">
              <Mic size={14} className="inline mr-1.5" />
              Échantillon de voix à cloner{" "}
              <span className="text-slate-500 font-normal">(optionnel, 3–30 sec recommandé)</span>
            </label>

            {voiceSample ? (
              <div className="flex items-center gap-3 bg-emerald-500/10 border border-emerald-500/30 rounded-xl px-4 py-3">
                <CheckCircle size={18} className="text-emerald-400 flex-shrink-0" />
                <div className="flex-1 min-w-0">
                  <p className="text-emerald-300 text-sm font-medium truncate">{voiceSample.name}</p>
                  <p className="text-slate-500 text-xs">{(voiceSample.size / 1024).toFixed(0)} KB</p>
                </div>
                <button onClick={() => setVoiceSample(null)}
                  className="text-slate-500 hover:text-red-400 transition-colors flex-shrink-0">
                  <X size={16} />
                </button>
              </div>
            ) : (
              <div {...getRootProps()}
                className={`border-2 border-dashed rounded-xl px-4 py-6 text-center cursor-pointer transition-all
                  ${isDragActive
                    ? "border-cyan-500 bg-cyan-500/10"
                    : "border-slate-700 hover:border-slate-500 bg-slate-900/50"
                  }`}>
                <input {...getInputProps()} />
                <Upload size={24} className="text-slate-500 mx-auto mb-2" />
                <p className="text-slate-400 text-sm">
                  {isDragActive ? "Déposez l'audio ici..." : "Glissez un fichier audio ou cliquez"}
                </p>
                <p className="text-slate-600 text-xs mt-1">.wav, .mp3, .ogg, .m4a, .flac</p>
              </div>
            )}
          </div>

          {/* Language */}
          <div>
            <label className="block text-slate-300 text-sm font-medium mb-2">
              <Globe size={14} className="inline mr-1.5" />
              Langue du texte
            </label>
            <div className="grid grid-cols-2 gap-2">
              {LANGUAGES.map((lang) => (
                <button key={lang.code} onClick={() => setLanguage(lang.code)}
                  className={`px-3 py-2 rounded-xl text-sm text-left transition-all ${
                    language === lang.code
                      ? "bg-cyan-600/20 border border-cyan-500/40 text-cyan-300"
                      : "bg-slate-900 border border-slate-700 text-slate-400 hover:text-white"
                  }`}>
                  {lang.label}
                </button>
              ))}
            </div>
          </div>

          {/* Text */}
          <div>
            <div className="flex items-center justify-between mb-2">
              <label className="text-slate-300 text-sm font-medium">Texte à synthétiser</label>
              <span className="text-slate-500 text-xs">{text.length}/1000</span>
            </div>
            <textarea value={text} onChange={(e) => setText(e.target.value.slice(0, 1000))}
              placeholder="Entrez le texte qui sera lu avec la voix clonée..."
              rows={5}
              className="w-full bg-slate-900 border border-slate-700 rounded-xl px-4 py-3 text-white text-sm
                         placeholder-slate-600 resize-none focus:outline-none focus:border-cyan-500/50 transition-colors" />
          </div>

          {/* Examples */}
          <div>
            <p className="text-slate-500 text-xs mb-2">Exemples rapides :</p>
            <div className="space-y-1.5">
              {examples.map((ex, i) => (
                <button key={i} onClick={() => setText(ex)}
                  className="w-full text-left text-xs text-slate-500 hover:text-slate-300 px-3 py-2
                             bg-slate-900/50 hover:bg-slate-800 rounded-lg transition-colors line-clamp-1">
                  → {ex}
                </button>
              ))}
            </div>
          </div>

          {/* Generate button */}
          <button onClick={handleGenerate} disabled={!text.trim() || generating}
            className={`w-full py-4 rounded-xl font-semibold text-sm flex items-center justify-center gap-2 transition-all
              ${!text.trim() || generating
                ? "bg-slate-800 text-slate-500 cursor-not-allowed"
                : "bg-gradient-to-r from-cyan-600 to-violet-600 hover:from-cyan-500 hover:to-violet-500 text-white shadow-lg"
              }`}>
            {generating ? (
              <><Loader2 size={18} className="animate-spin" />Génération en cours...</>
            ) : (
              <><Mic size={18} />{voiceSample ? "Cloner la voix et générer" : "Générer l'audio"}</>
            )}
          </button>
        </div>

        {/* Right column — result */}
        <div>
          <AnimatePresence>
            {result ? (
              <motion.div key="result" initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}
                className="space-y-4">
                <div className="bg-slate-900 border border-slate-700 rounded-2xl p-6">
                  <div className="flex items-center gap-3 mb-4">
                    <div className="w-10 h-10 rounded-xl bg-cyan-600/20 flex items-center justify-center">
                      <AudioLines size={20} className="text-cyan-400" />
                    </div>
                    <div>
                      <p className="text-white text-sm font-medium">Audio généré</p>
                      <p className="text-slate-500 text-xs">{result.model_used}</p>
                    </div>
                    <div className="ml-auto">
                      <span className="bg-emerald-500/20 text-emerald-400 text-xs px-2 py-1 rounded-full">
                        ✓ Prêt
                      </span>
                    </div>
                  </div>

                  <audio controls src={result.audio_url} className="w-full mb-4"
                    style={{ colorScheme: "dark" }} />

                  <div className="grid grid-cols-3 gap-3">
                    <div className="bg-slate-800 rounded-xl p-3 text-center">
                      <p className="text-white text-base font-bold">{result.duration?.toFixed(1)}s</p>
                      <p className="text-slate-500 text-xs">Durée</p>
                    </div>
                    <div className="bg-slate-800 rounded-xl p-3 text-center">
                      <p className="text-cyan-400 text-base font-bold uppercase">{result.language}</p>
                      <p className="text-slate-500 text-xs">Langue</p>
                    </div>
                    <div className="bg-slate-800 rounded-xl p-3 text-center">
                      <p className="text-violet-400 text-base font-bold">
                        {voiceSample ? "Cloné" : "Défaut"}
                      </p>
                      <p className="text-slate-500 text-xs">Voix</p>
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <a href={result.audio_url} download={`deepfake_${result.gen_id}.wav`}
                    className="flex items-center justify-center gap-2 py-3 bg-slate-900 border border-slate-700
                               hover:border-slate-500 rounded-xl text-slate-300 text-sm transition-colors">
                    <Download size={16} />Télécharger
                  </a>
                  <button onClick={() => window.location.href = "/detect"}
                    className="flex items-center justify-center gap-2 py-3 bg-violet-600/15 border border-violet-500/30
                               hover:bg-violet-600/25 rounded-xl text-violet-300 text-sm transition-colors">
                    <AudioLines size={16} />Tester détection
                  </button>
                </div>
              </motion.div>
            ) : (
              <motion.div key="empty"
                className="h-full min-h-80 flex items-center justify-center bg-slate-900/30 border border-slate-800 rounded-2xl">
                <div className="text-center px-6">
                  <div className="w-16 h-16 rounded-2xl bg-slate-800 flex items-center justify-center mx-auto mb-4">
                    <AudioLines size={28} className="text-slate-600" />
                  </div>
                  <p className="text-slate-400 text-sm font-medium mb-2">Prêt à générer</p>
                  <p className="text-slate-600 text-xs">
                    {voiceSample
                      ? `Voix "${voiceSample.name}" chargée — entrez un texte et cliquez Générer`
                      : "Uploadez un échantillon vocal pour cloner une voix, ou générez directement"}
                  </p>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>
    </div>
  );
}