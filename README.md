# 🎙️ Deepfake Audio Detector

Système complet de génération et détection de deepfakes audio utilisant des modèles d'IA.

## 🏗️ Architecture

```
deepfake-audio-detector/
├── backend/                    # FastAPI Python
│   ├── api/                    # Routes & endpoints
│   ├── models/                 # Modèles IA (détection + génération)
│   ├── utils/                  # Traitement audio, features
│   ├── data/                   # Scripts téléchargement datasets
│   └── scripts/                # Entraînement des modèles
├── frontend/                   # React + Tailwind
│   └── src/
│       ├── components/         # Composants réutilisables
│       ├── pages/              # Pages principales
│       ├── hooks/              # Custom hooks
│       └── utils/              # Utilitaires
├── notebooks/                  # Jupyter - exploration & analyse
├── .github/workflows/          # CI/CD GitHub Actions
├── docker-compose.yml
└── README.md
```

## 🚀 Installation rapide

### Prérequis
- Python 3.10+
- Node.js 18+
- Git
- FFmpeg (`sudo apt install ffmpeg` / `brew install ffmpeg`)

### 1. Cloner le repo
```bash
git clone https://github.com/VOTRE_USERNAME/deepfake-audio-detector.git
cd deepfake-audio-detector
```

### 2. Backend
```bash
cd backend
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Télécharger les datasets
```bash
python data/download_datasets.py
```

### 4. Entraîner le modèle de détection
```bash
python scripts/train_detector.py
```

### 5. Générer le dataset synthétique
```bash
python scripts/generate_synthetic.py
```

### 6. Lancer le backend
```bash
uvicorn api.main:app --reload --port 8000
```

### 7. Frontend
```bash
cd frontend
npm install
npm run dev
```

## 📊 Datasets utilisés

| Dataset | Type | Taille | Accès |
|---------|------|--------|-------|
| ASVspoof 2019 LA | Réel + Spoofed | ~5GB | Gratuit (formulaire) |
| VCTK Corpus | Voix réelles | ~10GB | Gratuit |
| Dataset généré | Synthétique TTS | Variable | Généré localement |

## 🤖 Modèles

### Détection (CNN-LSTM)
- **Input** : MFCC 40 coefficients + Mel-spectrogram
- **Architecture** : Conv2D → BatchNorm → LSTM → Dense → Softmax
- **Output** : Probabilité [réel, fake] + score de confiance

### Génération (deepfake)
- **TTS** : Coqui TTS (open-source, local)
- **Clone de voix** : SV2TTS (Speaker Verification to TTS)
- **Post-processing** : Ajustement pitch, tempo via librosa

## 🔌 API Endpoints

```
POST /api/detect          - Analyser un audio (upload fichier)
POST /api/generate        - Générer un deepfake audio
GET  /api/history         - Historique des analyses
GET  /api/stats           - Statistiques du modèle
GET  /api/health          - Santé du service
```

## 🐳 Docker

```bash
docker-compose up --build
```

## 📈 Performance du modèle

| Métrique | Score |
|----------|-------|
| Accuracy | ~94% |
| F1-Score | ~0.93 |
| AUC-ROC  | ~0.97 |
| EER      | ~6%   |

## 🔒 Éthique & Usage responsable

Ce projet est à but éducatif et de recherche en cybersécurité.
**Ne pas utiliser pour tromper des personnes réelles.**
