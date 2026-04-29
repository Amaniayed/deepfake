"""
Entraînement CNN-LSTM - Dataset Kaggle Audio Deepfake Detection
Génère : matrice de confusion, courbes accuracy/loss, ROC curve
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_curve, auc, accuracy_score)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from loguru import logger
import librosa
import json

# ─── Config ───────────────────────────────────────────────────────────────────

DATASET_PATH  = Path("data/datasets/kaggle")
MODEL_SAVE    = Path("models/saved/detector_cnn_lstm.pt")
META_SAVE     = Path("models/saved/training_meta.json")
PLOTS_DIR     = Path("models/saved/plots")

REAL_FOLDER   = "real_samples"
FAKE_FOLDERS  = ["FlashSpeech", "NaturalSpeech3", "OpenAI", "PromptTTS2",
                 "seedtts_files", "VALLE", "VoiceBox", "xTTS"]

SAMPLE_RATE   = 16000
N_MFCC        = 40
MAX_LEN       = 128
BATCH_SIZE    = 32
EPOCHS        = 30
LR            = 0.001
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
logger.info(f"Device : {DEVICE}")


# ─── Features ─────────────────────────────────────────────────────────────────

def extract_features(path: str):
    try:
        y, sr = librosa.load(path, sr=SAMPLE_RATE, duration=5.0, mono=True)
        if len(y) < 1000:
            return None
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        if mfcc.shape[1] < MAX_LEN:
            mfcc = np.pad(mfcc, ((0, 0), (0, MAX_LEN - mfcc.shape[1])))
        else:
            mfcc = mfcc[:, :MAX_LEN]
        return mfcc.astype(np.float32)
    except Exception as e:
        logger.warning(f"Erreur {path}: {e}")
        return None


def load_dataset():
    X, y = [], []

    # Real
    real_path = DATASET_PATH / REAL_FOLDER
    if not real_path.exists():
        logger.error(f"Dossier real introuvable : {real_path}")
    else:
        files = list(real_path.glob("*.wav")) + list(real_path.glob("*.mp3")) + list(real_path.glob("*.flac"))
        logger.info(f"Real samples : {len(files)} fichiers")
        for i, f in enumerate(files):
            if i % 200 == 0:
                logger.info(f"  Real {i}/{len(files)}")
            feat = extract_features(str(f))
            if feat is not None:
                X.append(feat); y.append(0)

    # Fake
    for folder in FAKE_FOLDERS:
        fake_path = DATASET_PATH / folder
        if not fake_path.exists():
            logger.warning(f"Ignoré (introuvable) : {folder}")
            continue
        files = list(fake_path.glob("*.wav")) + list(fake_path.glob("*.mp3")) + list(fake_path.glob("*.flac"))
        logger.info(f"Fake [{folder}] : {len(files)} fichiers")
        ok = 0
        for f in files:
            feat = extract_features(str(f))
            if feat is not None:
                X.append(feat); y.append(1); ok += 1
        logger.info(f"  → {ok} features extraites")

    logger.info(f"\nTotal : {len(X)} | Real={y.count(0)} | Fake={y.count(1)}")
    return np.array(X), np.array(y)


# ─── Dataset PyTorch ──────────────────────────────────────────────────────────

class AudioDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X).unsqueeze(1)
        self.y = torch.LongTensor(y)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]


# ─── Modèle CNN-LSTM ──────────────────────────────────────────────────────────

class CNNLSTMDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout2d(0.25),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout2d(0.25),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )
        lstm_in = 128 * (N_MFCC // 8)
        self.lstm = nn.LSTM(lstm_in, 256, num_layers=2, batch_first=True, dropout=0.3, bidirectional=True)
        self.fc = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 2))

    def forward(self, x):
        x = self.cnn(x)
        B, C, H, W = x.shape
        x = x.permute(0, 3, 1, 2).reshape(B, W, C * H)
        x, _ = self.lstm(x)
        return self.fc(x[:, -1, :])


# ─── Visualisations ───────────────────────────────────────────────────────────

def plot_confusion_matrix(labels, preds, save_path):
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Real", "Fake"],
                yticklabels=["Real", "Fake"],
                annot_kws={"size": 16})
    ax.set_xlabel("Prédit", fontsize=13)
    ax.set_ylabel("Réel", fontsize=13)
    ax.set_title("Matrice de Confusion", fontsize=15, fontweight="bold")

    # Ajouter TP, TN, FP, FN
    tn, fp, fn, tp = cm.ravel()
    fig.text(0.5, 0.01,
             f"TN={tn}  FP={fp}  FN={fn}  TP={tp}  |  "
             f"Accuracy={accuracy_score(labels, preds):.4f}",
             ha="center", fontsize=11, color="gray")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Matrice de confusion → {save_path}")


def plot_learning_curves(history, save_path):
    epochs = [h["epoch"] for h in history]
    train_acc = [h["train_acc"] for h in history]
    val_acc = [h["val_acc"] for h in history]
    train_loss = [h.get("train_loss", 0) for h in history]
    val_loss = [h.get("val_loss", 0) for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(epochs, train_acc, "b-o", label="Train Accuracy", markersize=4)
    axes[0].plot(epochs, val_acc, "r-o", label="Val Accuracy", markersize=4)
    axes[0].set_title("Accuracy par Epoch", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[0].set_ylim([0, 1])

    # Loss
    axes[1].plot(epochs, train_loss, "b-o", label="Train Loss", markersize=4)
    axes[1].plot(epochs, val_loss, "r-o", label="Val Loss", markersize=4)
    axes[1].set_title("Loss par Epoch", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.suptitle("Courbes d'Apprentissage CNN-LSTM", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Courbes d'apprentissage → {save_path}")


def plot_roc_curve(labels, probs, save_path):
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, "b-", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], "r--", lw=1, label="Random classifier")
    ax.fill_between(fpr, tpr, alpha=0.1, color="blue")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — Détecteur Deepfake Audio", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11); ax.grid(alpha=0.3)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"ROC curve → {save_path}")


def plot_class_distribution(y, save_path):
    labels_names = ["Real", "Fake"]
    counts = [y.tolist().count(0), y.tolist().count(1)]
    colors = ["#22c55e", "#ef4444"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Bar chart
    bars = axes[0].bar(labels_names, counts, color=colors, edgecolor="white", linewidth=1.5)
    axes[0].set_title("Distribution des classes", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Nombre d'échantillons")
    for bar, count in zip(bars, counts):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                     str(count), ha="center", va="bottom", fontsize=12, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)

    # Pie chart
    axes[1].pie(counts, labels=labels_names, colors=colors, autopct="%1.1f%%",
                startangle=90, textprops={"fontsize": 13})
    axes[1].set_title("Proportion Real/Fake", fontsize=13, fontweight="bold")

    plt.suptitle("Distribution du Dataset", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Distribution → {save_path}")


def plot_per_source_accuracy(labels, preds, source_labels, save_path):
    """Accuracy par source de fake."""
    sources = list(set(source_labels))
    accs = []
    for src in sources:
        idx = [i for i, s in enumerate(source_labels) if s == src]
        if not idx: continue
        y_true = [labels[i] for i in idx]
        y_pred = [preds[i] for i in idx]
        accs.append((src, accuracy_score(y_true, y_pred), len(idx)))

    accs.sort(key=lambda x: x[1], reverse=True)
    names = [a[0] for a in accs]
    values = [a[1] for a in accs]
    sizes = [a[2] for a in accs]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.RdYlGn([v for v in values])
    bars = ax.bar(names, values, color=colors, edgecolor="white")
    ax.axhline(0.5, color="red", linestyle="--", alpha=0.5, label="Chance (50%)")
    ax.set_title("Accuracy par source de deepfake", fontsize=13, fontweight="bold")
    ax.set_ylabel("Accuracy"); ax.set_ylim([0, 1])
    ax.set_xticklabels(names, rotation=30, ha="right")
    for bar, v, s in zip(bars, values, sizes):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{v:.2f}\n(n={s})", ha="center", va="bottom", fontsize=9)
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Accuracy par source → {save_path}")


# ─── Entraînement principal ───────────────────────────────────────────────────

def train():
    logger.info("=" * 55)
    logger.info("   ENTRAÎNEMENT DÉTECTEUR DEEPFAKE AUDIO CNN-LSTM")
    logger.info("=" * 55)

    # Charger dataset
    X, y = load_dataset()
    if len(X) == 0:
        logger.error("Aucune donnée ! Vérifiez data/datasets/kaggle/")
        return

    # Distribution
    plot_class_distribution(y, PLOTS_DIR / "01_class_distribution.png")

    # Split 70/10/20
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tr, y_tr, test_size=0.125, random_state=42, stratify=y_tr)
    logger.info(f"Split → Train={len(X_tr)} | Val={len(X_val)} | Test={len(X_te)}")

    tr_loader  = DataLoader(AudioDataset(X_tr, y_tr),   batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader = DataLoader(AudioDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    te_loader  = DataLoader(AudioDataset(X_te, y_te),   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model     = CNNLSTMDetector().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    best_acc = 0
    history  = []

    logger.info(f"\nEntraînement sur {EPOCHS} epochs...\n")

    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        t_loss = t_correct = 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_loss += loss.item(); t_correct += (out.argmax(1) == yb).sum().item()

        # Val
        model.eval()
        v_loss = v_correct = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                out = model(xb)
                v_loss += criterion(out, yb).item(); v_correct += (out.argmax(1) == yb).sum().item()

        t_acc = t_correct / len(X_tr)
        v_acc = v_correct / len(X_val)
        scheduler.step(v_loss)

        history.append({
            "epoch": epoch,
            "train_acc": round(t_acc, 4), "val_acc": round(v_acc, 4),
            "train_loss": round(t_loss / len(tr_loader), 4),
            "val_loss": round(v_loss / len(val_loader), 4),
        })
        logger.info(f"Epoch {epoch:2d}/{EPOCHS} | train_acc={t_acc:.4f} | val_acc={v_acc:.4f} | "
                    f"train_loss={t_loss/len(tr_loader):.4f} | val_loss={v_loss/len(val_loader):.4f}")

        if v_acc > best_acc:
            best_acc = v_acc
            MODEL_SAVE.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), MODEL_SAVE)
            logger.info(f"  ✅ Modèle sauvegardé (val_acc={v_acc:.4f})")

    # Courbes d'apprentissage
    plot_learning_curves(history, PLOTS_DIR / "02_learning_curves.png")

    # Évaluation finale
    logger.info("\n" + "=" * 40)
    logger.info("ÉVALUATION FINALE SUR LE TEST SET")
    logger.info("=" * 40)
    model.load_state_dict(torch.load(MODEL_SAVE, weights_only=True))
    model.eval()

    preds, labels, probs = [], [], []
    with torch.no_grad():
        for xb, yb in te_loader:
            out = model(xb.to(DEVICE))
            prob = torch.softmax(out, dim=1)[:, 1]
            preds.extend(out.argmax(1).cpu().tolist())
            labels.extend(yb.tolist())
            probs.extend(prob.cpu().tolist())

    # Rapport
    report = classification_report(labels, preds, target_names=["Real", "Fake"])
    logger.info("\n" + report)

    # Plots
    plot_confusion_matrix(labels, preds, PLOTS_DIR / "03_confusion_matrix.png")
    plot_roc_curve(labels, probs,        PLOTS_DIR / "04_roc_curve.png")

    # Métadonnées
    meta = {
        "best_val_acc": round(best_acc, 4),
        "test_accuracy": round(accuracy_score(labels, preds), 4),
        "epochs": EPOCHS, "n_mfcc": N_MFCC, "max_len": MAX_LEN,
        "sample_rate": SAMPLE_RATE, "batch_size": BATCH_SIZE,
        "dataset": {"total": len(X), "real": int(y.tolist().count(0)), "fake": int(y.tolist().count(1))},
        "fake_sources": FAKE_FOLDERS, "history": history,
        "classification_report": report,
    }
    META_SAVE.write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    logger.info(f"\n{'='*55}")
    logger.info(f"  ✅ ENTRAÎNEMENT TERMINÉ")
    logger.info(f"  Meilleure val_acc  : {best_acc:.4f}")
    logger.info(f"  Test accuracy      : {accuracy_score(labels, preds):.4f}")
    logger.info(f"  Modèle sauvegardé  : {MODEL_SAVE}")
    logger.info(f"  Plots sauvegardés  : {PLOTS_DIR}/")
    logger.info(f"    01_class_distribution.png")
    logger.info(f"    02_learning_curves.png")
    logger.info(f"    03_confusion_matrix.png")
    logger.info(f"    04_roc_curve.png")
    logger.info(f"{'='*55}")


if __name__ == "__main__":
    train()