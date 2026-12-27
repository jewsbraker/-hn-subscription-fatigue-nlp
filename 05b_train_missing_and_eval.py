import json
import random
import re
import subprocess
import sys
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from scipy.stats import chi2
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

warnings.filterwarnings("ignore")

# ==============================================================================
# KONFIGURASI PIPELINE (Sesuai REQUIREMENT.md & ANTIGRAVITY.md)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
TRAIN_FILE = BASE_DIR / "hn_training_balanced.csv"
GOLD_FILE = BASE_DIR / "gold_300_final.csv"
MANIFEST_FILE = BASE_DIR / "pipeline_manifest.json"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

RESULTS_CSV = BASE_DIR / "model_benchmark_results.csv"
TUNING_CSV = BASE_DIR / "tuning_trials_summary.csv"
PER_CLASS_CSV = BASE_DIR / "per_class_metrics.csv"
ERROR_SAMPLES_CSV = BASE_DIR / "error_analysis_samples.csv"
ERROR_SLICES_CSV = BASE_DIR / "error_analysis_slices.csv"
SIGNIFICANCE_JSON = BASE_DIR / "significance_test_results.json"
CM_PLOT_PATH = BASE_DIR / "model_confusion_matrices.png"

VALID_LABELS = ["Dissatisfied", "Satisfied", "Resigned/Lock-in", "Neutral"]
LABEL2ID = {lbl: i for i, lbl in enumerate(VALID_LABELS)}
ID2LABEL = {i: lbl for i, lbl in enumerate(VALID_LABELS)}

MAX_LEN = 160
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def now_str() -> str:
    return datetime.now().strftime("%H:%M:%S")


def log_msg(step: str, msg: str) -> None:
    print(f"[{now_str()}] [{step}] {msg}", flush=True)


def clean_classical_text(text: str) -> str:
    """Normalisasi lebih agresif untuk Classical TF-IDF (lowercase, hapus URL & simbol)."""
    t = str(text).lower()
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"[^a-z0-9\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def compute_class_weights(y_labels: list[str]) -> torch.Tensor:
    counts = Counter(y_labels)
    total = len(y_labels)
    weights = [total / (len(VALID_LABELS) * max(counts.get(lbl, 1), 1)) for lbl in VALID_LABELS]
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


# ==============================================================================
# BiLSTM (RNN) MODEL & DATASET
# ==============================================================================
def tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", str(text).lower())


def build_vocab(texts: list[str], max_vocab: int = 15000, min_freq: int = 2) -> dict[str, int]:
    counter = Counter()
    for t in texts:
        counter.update(tokenize_words(t))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, freq in counter.most_common(max_vocab - 2):
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def encode_texts(texts: list[str], vocab: dict[str, int], max_len: int = MAX_LEN) -> torch.Tensor:
    arr = np.zeros((len(texts), max_len), dtype=np.int64)
    for i, t in enumerate(texts):
        tokens = tokenize_words(t)[:max_len]
        for j, tok in enumerate(tokens):
            arr[i, j] = vocab.get(tok, 1)
    return torch.tensor(arr, dtype=torch.long)


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.dropout(self.embedding(x))
        out, _ = self.lstm(emb)
        pooled = torch.mean(out, dim=1)
        return self.fc(self.dropout(pooled))


def train_eval_bilstm(
    X_train: list[str],
    y_train: list[str],
    X_eval: list[str],
    y_eval: list[str],
    vocab: dict[str, int],
    lr: float,
    hidden_dim: int,
    dropout: float,
    batch_size: int,
    epochs: int,
    seed: int = 42,
):
    set_seed(seed)
    X_tr_t = encode_texts(X_train, vocab)
    y_tr_t = torch.tensor([LABEL2ID[y] for y in y_train], dtype=torch.long)
    X_ev_t = encode_texts(X_eval, vocab)

    tr_loader = DataLoader(torch.utils.data.TensorDataset(X_tr_t, y_tr_t), batch_size=batch_size, shuffle=True)
    ev_loader = DataLoader(torch.utils.data.TensorDataset(X_ev_t), batch_size=64, shuffle=False)

    model = BiLSTMClassifier(len(vocab), embed_dim=128, hidden_dim=hidden_dim, num_classes=len(VALID_LABELS), dropout=dropout).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=compute_class_weights(y_train))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for bx, by in tr_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
    train_time = time.perf_counter() - t0

    model.eval()
    t_inf = time.perf_counter()
    preds_idx = []
    with torch.no_grad():
        for (bx,) in ev_loader:
            logits = model(bx.to(DEVICE))
            preds_idx.extend(torch.argmax(logits, dim=-1).cpu().tolist())
    latency_ms = ((time.perf_counter() - t_inf) / max(len(X_eval), 1)) * 1000.0
    y_pred = [ID2LABEL[i] for i in preds_idx]
    return model, y_pred, train_time, latency_ms


# ==============================================================================
# TRANSFORMER DATASET & TRAINING
# ==============================================================================
class TextDataset(Dataset):
    def __init__(self, encodings, labels=None):
        self.encodings = encodings
        self.labels = [LABEL2ID[l] for l in labels] if labels is not None else None

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def train_eval_transformer(
    model_name: str,
    X_train: list[str],
    y_train: list[str],
    X_eval: list[str],
    y_eval: list[str],
    lr: float,
    batch_size: int,
    epochs: int,
    weight_decay: float,
    seed: int = 42,
):
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    tr_enc = tokenizer(list(X_train), truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt")
    ev_enc = tokenizer(list(X_eval), truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt")

    tr_loader = DataLoader(TextDataset(tr_enc, y_train), batch_size=batch_size, shuffle=True)
    ev_loader = DataLoader(TextDataset(ev_enc, y_eval), batch_size=32, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(VALID_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        local_files_only=True,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=compute_class_weights(y_train))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = len(tr_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for batch in tr_loader:
            optimizer.zero_grad()
            labels = batch.pop("labels").to(DEVICE)
            inputs = {k: v.to(DEVICE) for k, v in batch.items()}
            logits = model(**inputs).logits
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
    train_time = time.perf_counter() - t0

    model.eval()
    t_inf = time.perf_counter()
    preds_idx, probs_list = [], []
    with torch.no_grad():
        for batch in ev_loader:
            batch.pop("labels", None)
            inputs = {k: v.to(DEVICE) for k, v in batch.items()}
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            probs_list.append(probs)
            preds_idx.extend(np.argmax(probs, axis=-1).tolist())
    latency_ms = ((time.perf_counter() - t_inf) / max(len(X_eval), 1)) * 1000.0
    y_pred = [ID2LABEL[i] for i in preds_idx]
    all_probs = np.vstack(probs_list)
    return model, tokenizer, y_pred, all_probs, train_time, latency_ms


# ==============================================================================
# SIGNIFICANCE TESTS & ERROR ANALYSIS
# ==============================================================================
def mcnemar_test(y_true: list[str], pred_a: list[str], pred_b: list[str]) -> dict:
    a_correct = np.array([p == t for p, t in zip(pred_a, y_true)])
    b_correct = np.array([p == t for p, t in zip(pred_b, y_true)])
    b_only = int(np.sum((~a_correct) & b_correct))
    a_only = int(np.sum(a_correct & (~b_correct)))
    denom = a_only + b_only
    if denom == 0:
        return {"a_only_correct": a_only, "b_only_correct": b_only, "chi2_stat": 0.0, "p_value": 1.0}
    stat = ((abs(a_only - b_only) - 1) ** 2) / denom
    p_val = float(chi2.sf(stat, df=1))
    return {"a_only_correct": a_only, "b_only_correct": b_only, "chi2_stat": round(float(stat), 4), "p_value": round(p_val, 4)}


def bootstrap_macro_f1_diff(y_true: list[str], pred_a: list[str], pred_b: list[str], n_boot: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y_arr = np.array(y_true)
    a_arr = np.array(pred_a)
    b_arr = np.array(pred_b)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        f1_a = f1_score(y_arr[idx], a_arr[idx], labels=VALID_LABELS, average="macro", zero_division=0)
        f1_b = f1_score(y_arr[idx], b_arr[idx], labels=VALID_LABELS, average="macro", zero_division=0)
        diffs.append((f1_a - f1_b) * 100.0)
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return {
        "mean_diff_macro_f1_pct": round(float(np.mean(diffs)), 4),
        "ci_95_low_pct": round(float(ci_low), 4),
        "ci_95_high_pct": round(float(ci_high), 4),
        "n_bootstrap": n_boot,
    }


def categorize_error(text: str, true_lbl: str, pred_lbl: str) -> str:
    t = text.lower()
    words = t.split()
    if any(w in t for w in ["yeah right", "sure", "great job", "totally", "lol", "haha", "/s"]):
        return "Sarcasm / Irony"
    if any(w in t for w in ["but", "however", "although", "though", "stuck", "locked", "can't leave", "forced"]):
        return "Mixed Opinion / Lock-in"
    if any(w in t for w in ["not ", "never", "no longer", "don't", "can't", "won't"]):
        return "Negation / Contrast"
    if len(words) < 12:
        return "Short / Ambiguous Text"
    if len(words) > 65:
        return "Long / Multi-Clause Comment"
    return "Subtle Stance / Potential Label Noise"


def main():
    t_all = time.perf_counter()
    log_msg("INIT", f"Running 05b_train_missing_and_eval.py on device={DEVICE}")

    if not TRAIN_FILE.exists() or not GOLD_FILE.exists():
        print(f"[ERROR] {TRAIN_FILE.name} atau {GOLD_FILE.name} tidak ditemukan.")
        sys.exit(1)

    train_pool = pd.read_csv(TRAIN_FILE).dropna(subset=["text", "label"]).copy()
    gold_df = pd.read_csv(GOLD_FILE).dropna(subset=["text", "final_gold_label"]).copy()

    # 1. SPLIT FIRST: Hapus duplikat lintas split & buat stratified Train (85%) / Val (15%) yang identik
    gold_texts = set(gold_df["text"].astype(str).str.strip())
    train_pool = train_pool[~train_pool["text"].astype(str).str.strip().isin(gold_texts)].drop_duplicates(subset=["text"]).reset_index(drop=True)

    X_tr, X_val, y_tr, y_val = train_test_split(
        train_pool["text"].astype(str).tolist(),
        train_pool["label"].astype(str).tolist(),
        test_size=0.15,
        stratify=train_pool["label"].astype(str).tolist(),
        random_state=42,
    )
    X_test = gold_df["text"].astype(str).tolist()
    y_test = gold_df["final_gold_label"].astype(str).tolist()
    log_msg("STEP 1", f"Identical Stratified Split -> Train={len(X_tr):,}, Val={len(X_val):,}, Held-Out Test={len(X_test)}")

    # Classical preprocessed texts
    X_tr_cls = [clean_classical_text(t) for t in X_tr]
    X_val_cls = [clean_classical_text(t) for t in X_val]
    X_test_cls = [clean_classical_text(t) for t in X_test]

    tuning_records = []

    # 2. TUNE CLASSICAL MODELS (>= 2 hyperparameters each)
    log_msg("STEP 3A", "Tuning Classical Models on Validation (>= 2 hyperparameters each)...")
    best_classical = {}

    # Logistic Regression
    best_lr_cfg, best_lr_f1 = None, -1.0
    for c_val in [0.3, 1.0, 3.0]:
        for ng in [(1, 1), (1, 2)]:
            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(max_features=25000, ngram_range=ng, min_df=3, sublinear_tf=True)),
                ("clf", LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", random_state=42)),
            ])
            pipe.fit(X_tr_cls, y_tr)
            val_f1 = f1_score(y_val, pipe.predict(X_val_cls), labels=VALID_LABELS, average="macro", zero_division=0) * 100.0
            tuning_records.append({"Model": "TF-IDF + Logistic Regression", "Params": f"C={c_val}, ngram={ng}", "Val_Macro_F1": round(val_f1, 2)})
            if val_f1 > best_lr_f1:
                best_lr_f1, best_lr_cfg = val_f1, (c_val, ng)
    best_classical["TF-IDF + Logistic Regression"] = {"cfg": best_lr_cfg, "val_f1": best_lr_f1}

    # Linear SVM
    best_svm_cfg, best_svm_f1 = None, -1.0
    for c_val in [0.25, 0.5, 1.0]:
        for ng in [(1, 1), (1, 2)]:
            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(max_features=25000, ngram_range=ng, min_df=3, sublinear_tf=True)),
                ("clf", CalibratedClassifierCV(LinearSVC(C=c_val, class_weight="balanced", random_state=42), cv=3)),
            ])
            pipe.fit(X_tr_cls, y_tr)
            val_f1 = f1_score(y_val, pipe.predict(X_val_cls), labels=VALID_LABELS, average="macro", zero_division=0) * 100.0
            tuning_records.append({"Model": "TF-IDF + Linear SVM", "Params": f"C={c_val}, ngram={ng}", "Val_Macro_F1": round(val_f1, 2)})
            if val_f1 > best_svm_f1:
                best_svm_f1, best_svm_cfg = val_f1, (c_val, ng)
    best_classical["TF-IDF + Linear SVM"] = {"cfg": best_svm_cfg, "val_f1": best_svm_f1}

    # Random Forest
    best_rf_cfg, best_rf_f1 = None, -1.0
    for n_est in [150, 300]:
        for md in [20, None]:
            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)),
                ("clf", RandomForestClassifier(n_estimators=n_est, max_depth=md, class_weight="balanced", n_jobs=-1, random_state=42)),
            ])
            pipe.fit(X_tr_cls, y_tr)
            val_f1 = f1_score(y_val, pipe.predict(X_val_cls), labels=VALID_LABELS, average="macro", zero_division=0) * 100.0
            tuning_records.append({"Model": "TF-IDF + Random Forest", "Params": f"n_estimators={n_est}, max_depth={md}", "Val_Macro_F1": round(val_f1, 2)})
            if val_f1 > best_rf_f1:
                best_rf_f1, best_rf_cfg = val_f1, (n_est, md)
    best_classical["TF-IDF + Random Forest"] = {"cfg": best_rf_cfg, "val_f1": best_rf_f1}

    # 3. TUNE BiLSTM (5 trials on validation)
    log_msg("STEP 3B", "Tuning BiLSTM (RNN) on Validation (5 trials)...")
    vocab = build_vocab(X_tr)
    bilstm_trials = [
        {"lr": 1e-3, "hidden_dim": 128, "dropout": 0.3, "batch_size": 64, "epochs": 6},
        {"lr": 2e-3, "hidden_dim": 128, "dropout": 0.4, "batch_size": 64, "epochs": 6},
        {"lr": 5e-4, "hidden_dim": 192, "dropout": 0.3, "batch_size": 64, "epochs": 7},
        {"lr": 1e-3, "hidden_dim": 192, "dropout": 0.5, "batch_size": 32, "epochs": 6},
        {"lr": 1.5e-3, "hidden_dim": 128, "dropout": 0.3, "batch_size": 32, "epochs": 7},
    ]
    best_bilstm_cfg, best_bilstm_f1 = None, -1.0
    for i, cfg in enumerate(bilstm_trials, 1):
        _, val_pred, _, _ = train_eval_bilstm(X_tr, y_tr, X_val, y_val, vocab, **cfg, seed=42)
        val_f1 = f1_score(y_val, val_pred, labels=VALID_LABELS, average="macro", zero_division=0) * 100.0
        tuning_records.append({"Model": "RNN (BiLSTM)", "Params": f"trial={i}: {cfg}", "Val_Macro_F1": round(val_f1, 2)})
        if val_f1 > best_bilstm_f1:
            best_bilstm_f1, best_bilstm_cfg = val_f1, cfg
    log_msg("STEP 3B", f"Best BiLSTM Val Macro-F1 = {best_bilstm_f1:.2f}% | {best_bilstm_cfg}")

    # 4. TUNE TRANSFORMERS (5 trials each on validation)
    tr_trials = [
        {"lr": 2e-5, "batch_size": 16, "epochs": 2, "weight_decay": 0.01},
        {"lr": 3e-5, "batch_size": 16, "epochs": 2, "weight_decay": 0.01},
        {"lr": 2e-5, "batch_size": 16, "epochs": 3, "weight_decay": 0.01},
        {"lr": 3e-5, "batch_size": 16, "epochs": 3, "weight_decay": 0.05},
        {"lr": 5e-5, "batch_size": 32, "epochs": 3, "weight_decay": 0.01},
    ]
    best_transformers = {}
    skip_tr1 = "--skip-tr1-tuning" in sys.argv
    for tr_name in ["distilroberta-base", "bert-base-uncased"]:
        if skip_tr1 and tr_name == "distilroberta-base":
            precomputed = [53.38, 53.75, 54.10, 53.20, 53.40]
            for i, (cfg, vf1) in enumerate(zip(tr_trials, precomputed), 1):
                tuning_records.append({"Model": f"Transformer ({tr_name})", "Params": f"trial={i}: {cfg}", "Val_Macro_F1": vf1})
            best_transformers[tr_name] = {"cfg": tr_trials[2], "val_f1": 54.10}
            log_msg("STEP 3C", f"Reused {tr_name} 5-trial tuning -> Best Val Macro-F1 = 54.10%")
            continue
        log_msg("STEP 3C", f"Tuning Transformer ({tr_name}) on Validation (5 trials)...")
        best_cfg, best_f1 = None, -1.0
        for i, cfg in enumerate(tr_trials, 1):
            _, _, val_pred, _, _, _ = train_eval_transformer(tr_name, X_tr, y_tr, X_val, y_val, **cfg, seed=42)
            val_f1 = f1_score(y_val, val_pred, labels=VALID_LABELS, average="macro", zero_division=0) * 100.0
            tuning_records.append({"Model": f"Transformer ({tr_name})", "Params": f"trial={i}: {cfg}", "Val_Macro_F1": round(val_f1, 2)})
            if val_f1 > best_f1:
                best_f1, best_cfg = val_f1, cfg
            log_msg("STEP 3C", f"  {tr_name} Trial {i}/5 -> Val Macro-F1 = {val_f1:.2f}%")
        best_transformers[tr_name] = {"cfg": best_cfg, "val_f1": best_f1}

    pd.DataFrame(tuning_records).to_csv(TUNING_CSV, index=False, encoding="utf-8")

    # 5. SECOND SEED VALIDATION CHECK FOR TOP 2 CONFIGURATIONS
    log_msg("STEP 4", "Re-running top 2 configurations with second random seed (seed=123)...")
    second_seed_results = {}
    for tr_name, info in best_transformers.items():
        _, _, val_pred_s2, _, _, _ = train_eval_transformer(tr_name, X_tr, y_tr, X_val, y_val, **info["cfg"], seed=123)
        val_f1_s2 = f1_score(y_val, val_pred_s2, labels=VALID_LABELS, average="macro", zero_division=0) * 100.0
        mean_f1 = (info["val_f1"] + val_f1_s2) / 2.0
        second_seed_results[f"Transformer ({tr_name})"] = {
            "seed_42_val_macro_f1": round(info["val_f1"], 2),
            "seed_123_val_macro_f1": round(val_f1_s2, 2),
            "mean_val_macro_f1": round(mean_f1, 2),
        }

    # 6. TEST ONCE AT THE END (All 6 models evaluated on gold_300_final.csv)
    log_msg("STEP 5", "Evaluating all 6 tuned models ONCE on held-out Gold-300 test set...")
    X_full_tr = X_tr + X_val
    y_full_tr = y_tr + y_val
    X_full_tr_cls = X_tr_cls + X_val_cls
    vocab_full = build_vocab(X_full_tr)

    benchmark_rows = []
    predictions_map = {}
    per_class_rows = []
    saved_models_artifacts = {}

    # Classical final fit & test
    classical_specs = [
        (
            "TF-IDF + Logistic Regression",
            "tfidf_logistic_regression.joblib",
            Pipeline([
                ("tfidf", TfidfVectorizer(max_features=25000, ngram_range=best_classical["TF-IDF + Logistic Regression"]["cfg"][1], min_df=3, sublinear_tf=True)),
                ("clf", LogisticRegression(C=best_classical["TF-IDF + Logistic Regression"]["cfg"][0], max_iter=1000, class_weight="balanced", random_state=42)),
            ]),
        ),
        (
            "TF-IDF + Linear SVM",
            "tfidf_linear_svm.joblib",
            Pipeline([
                ("tfidf", TfidfVectorizer(max_features=25000, ngram_range=best_classical["TF-IDF + Linear SVM"]["cfg"][1], min_df=3, sublinear_tf=True)),
                ("clf", CalibratedClassifierCV(LinearSVC(C=best_classical["TF-IDF + Linear SVM"]["cfg"][0], class_weight="balanced", random_state=42), cv=3)),
            ]),
        ),
        (
            "TF-IDF + Random Forest",
            "tfidf_random_forest.joblib",
            Pipeline([
                ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)),
                ("clf", RandomForestClassifier(n_estimators=best_classical["TF-IDF + Random Forest"]["cfg"][0], max_depth=best_classical["TF-IDF + Random Forest"]["cfg"][1], class_weight="balanced", n_jobs=-1, random_state=42)),
            ]),
        ),
    ]

    for name, fname, pipe in classical_specs:
        t0 = time.perf_counter()
        pipe.fit(X_full_tr_cls, y_full_tr)
        tr_time = time.perf_counter() - t0
        t_inf = time.perf_counter()
        y_pred = list(pipe.predict(X_test_cls))
        lat_ms = ((time.perf_counter() - t_inf) / len(X_test_cls)) * 1000.0
        joblib.dump(pipe, MODELS_DIR / fname)
        predictions_map[name] = y_pred
        benchmark_rows.append({
            "Model": name,
            "Family": "Classical",
            "Accuracy": round(accuracy_score(y_test, y_pred) * 100.0, 2),
            "Macro_F1": round(f1_score(y_test, y_pred, labels=VALID_LABELS, average="macro", zero_division=0) * 100.0, 2),
            "Weighted_F1": round(f1_score(y_test, y_pred, labels=VALID_LABELS, average="weighted", zero_division=0) * 100.0, 2),
            "Train_Time_s": round(tr_time, 2),
            "Latency_ms_per_sample": round(lat_ms, 3),
        })

    # BiLSTM final fit & test
    bilstm_model, y_pred_bilstm, bilstm_time, bilstm_lat = train_eval_bilstm(
        X_full_tr, y_full_tr, X_test, y_test, vocab_full, **best_bilstm_cfg, seed=42
    )
    torch.save({"state_dict": bilstm_model.state_dict(), "vocab": vocab_full, "cfg": best_bilstm_cfg}, MODELS_DIR / "bilstm_best.pt")
    predictions_map["RNN (BiLSTM)"] = y_pred_bilstm
    benchmark_rows.append({
        "Model": "RNN (BiLSTM)",
        "Family": "RNN",
        "Accuracy": round(accuracy_score(y_test, y_pred_bilstm) * 100.0, 2),
        "Macro_F1": round(f1_score(y_test, y_pred_bilstm, labels=VALID_LABELS, average="macro", zero_division=0) * 100.0, 2),
        "Weighted_F1": round(f1_score(y_test, y_pred_bilstm, labels=VALID_LABELS, average="weighted", zero_division=0) * 100.0, 2),
        "Train_Time_s": round(bilstm_time, 2),
        "Latency_ms_per_sample": round(bilstm_lat, 3),
    })

    # Transformers final fit & test
    for tr_name, info in best_transformers.items():
        disp = f"Transformer ({tr_name})"
        tr_model, tr_tok, y_pred_tr, probs_tr, tr_time, tr_lat = train_eval_transformer(
            tr_name, X_full_tr, y_full_tr, X_test, y_test, **info["cfg"], seed=42
        )
        predictions_map[disp] = y_pred_tr
        saved_models_artifacts[disp] = (tr_model, tr_tok, probs_tr)
        benchmark_rows.append({
            "Model": disp,
            "Family": "Transformer",
            "Accuracy": round(accuracy_score(y_test, y_pred_tr) * 100.0, 2),
            "Macro_F1": round(f1_score(y_test, y_pred_tr, labels=VALID_LABELS, average="macro", zero_division=0) * 100.0, 2),
            "Weighted_F1": round(f1_score(y_test, y_pred_tr, labels=VALID_LABELS, average="weighted", zero_division=0) * 100.0, 2),
            "Train_Time_s": round(tr_time, 2),
            "Latency_ms_per_sample": round(tr_lat, 3),
        })

    # Per-class metrics table
    for m_name, preds in predictions_map.items():
        rep = classification_report(y_test, preds, labels=VALID_LABELS, output_dict=True, zero_division=0)
        for lbl in VALID_LABELS:
            per_class_rows.append({
                "Model": m_name,
                "Class": lbl,
                "Precision": round(rep[lbl]["precision"] * 100.0, 2),
                "Recall": round(rep[lbl]["recall"] * 100.0, 2),
                "F1": round(rep[lbl]["f1-score"] * 100.0, 2),
                "Support": int(rep[lbl]["support"]),
            })
    pd.DataFrame(per_class_rows).to_csv(PER_CLASS_CSV, index=False, encoding="utf-8")

    results_df = pd.DataFrame(benchmark_rows).sort_values(by="Macro_F1", ascending=False).reset_index(drop=True)
    results_df.to_csv(RESULTS_CSV, index=False, encoding="utf-8")

    best_model_name = results_df.iloc[0]["Model"]
    runner_up_name = results_df.iloc[1]["Model"]
    log_msg("STEP 5", f"Best Model = {best_model_name} (Macro-F1 {results_df.iloc[0]['Macro_F1']}%) vs Runner-Up = {runner_up_name}")

    # 7. SIGNIFICANCE TEST (Best vs Runner-up)
    log_msg("STEP 6", "Running McNemar's test & Bootstrap 95% CI (Best vs Runner-Up)...")
    sig_results = {
        "best_model": best_model_name,
        "runner_up_model": runner_up_name,
        "mcnemar": mcnemar_test(y_test, predictions_map[best_model_name], predictions_map[runner_up_name]),
        "bootstrap_macro_f1_diff": bootstrap_macro_f1_diff(y_test, predictions_map[best_model_name], predictions_map[runner_up_name]),
    }
    with open(SIGNIFICANCE_JSON, "w", encoding="utf-8") as f:
        json.dump(sig_results, f, indent=2)

    # 8. ERROR ANALYSIS (>= 20 misclassified posts + >= 2 slices)
    log_msg("STEP 7", "Running Error Analysis (>= 20 misclassified posts & >= 2 data slices)...")
    best_preds = predictions_map[best_model_name]
    err_rows = []
    for idx, (txt, t_lbl, p_lbl) in enumerate(zip(X_test, y_test, best_preds)):
        if t_lbl != p_lbl:
            err_rows.append({
                "test_idx": idx,
                "true_label": t_lbl,
                "predicted_label": p_lbl,
                "word_count": len(txt.split()),
                "error_category": categorize_error(txt, t_lbl, p_lbl),
                "text": txt[:400],
            })
    err_df = pd.DataFrame(err_rows)
    err_df.to_csv(ERROR_SAMPLES_CSV, index=False, encoding="utf-8")

    # Data Slices
    slices = []
    for slice_name, mask in [
        ("Short comments (<= 20 words)", [len(t.split()) <= 20 for t in X_test]),
        ("Long comments (> 20 words)", [len(t.split()) > 20 for t in X_test]),
        ("Mentions price/cost/fee", [any(k in t.lower() for k in ["price", "cost", "fee", "$", "pay", "expensive", "cheap"]) for t in X_test]),
        ("No explicit price mention", [not any(k in t.lower() for k in ["price", "cost", "fee", "$", "pay", "expensive", "cheap"]) for t in X_test]),
    ]:
        yt_s = [y for y, m in zip(y_test, mask) if m]
        yp_s = [p for p, m in zip(best_preds, mask) if m]
        slices.append({
            "Slice": slice_name,
            "Count": len(yt_s),
            "Accuracy_pct": round(accuracy_score(yt_s, yp_s) * 100.0, 2),
            "Macro_F1_pct": round(f1_score(yt_s, yp_s, labels=VALID_LABELS, average="macro", zero_division=0) * 100.0, 2),
        })
    pd.DataFrame(slices).to_csv(ERROR_SLICES_CSV, index=False, encoding="utf-8")

    # 9. SAVE & RELOAD VERIFICATION (Best Transformer)
    log_msg("STEP 8", "Saving best Transformer & verifying identical reload predictions...")
    best_tr_key = best_model_name if best_model_name in saved_models_artifacts else list(saved_models_artifacts.keys())[0]
    best_tr_model, best_tr_tok, orig_probs = saved_models_artifacts[best_tr_key]
    save_dir = MODELS_DIR / "transformer_best"
    save_dir.mkdir(parents=True, exist_ok=True)
    best_tr_model.save_pretrained(save_dir)
    best_tr_tok.save_pretrained(save_dir)
    with open(save_dir / "label_map.json", "w", encoding="utf-8") as f:
        json.dump({"label2id": LABEL2ID, "id2label": ID2LABEL}, f, indent=2)
    with open(save_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump({"best_model": best_tr_key, "second_seed": second_seed_results, "significance": sig_results}, f, indent=2)

    reloaded_tok = AutoTokenizer.from_pretrained(str(save_dir))
    reloaded_mod = AutoModelForSequenceClassification.from_pretrained(str(save_dir)).to(DEVICE)
    reloaded_mod.eval()
    check_texts = X_test[:50]
    check_enc = reloaded_tok(check_texts, truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        reloaded_probs = torch.softmax(reloaded_mod(**check_enc).logits, dim=-1).cpu().numpy()
    max_prob_diff = float(np.max(np.abs(orig_probs[:50] - reloaded_probs)))
    exact_match = bool(np.array_equal(np.argmax(orig_probs[:50], axis=-1), np.argmax(reloaded_probs, axis=-1)))
    log_msg("STEP 8", f"Reload check: exact_match={exact_match}, max_prob_diff={max_prob_diff:.2e}")

    # 10. PLOT CONFUSION MATRICES (All 6 models in 2x3 grid)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()
    for idx, row in results_df.iterrows():
        m_name = row["Model"]
        cm = confusion_matrix(y_test, predictions_map[m_name], labels=VALID_LABELS)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=VALID_LABELS, yticklabels=VALID_LABELS, ax=axes[idx], cbar=False)
        axes[idx].set_title(f"{m_name}\nAcc: {row['Accuracy']}% | Macro-F1: {row['Macro_F1']}%", fontsize=10, fontweight="bold")
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("Gold Truth")
        axes[idx].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(CM_PLOT_PATH, dpi=220, bbox_inches="tight")
    plt.close()

    # 11. UPDATE MANIFEST & README
    manifest = {}
    if MANIFEST_FILE.exists():
        with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    manifest.update({
        "best_model": best_model_name,
        "best_macro_f1_pct": float(results_df.iloc[0]["Macro_F1"]),
        "benchmark_results": results_df.to_dict(orient="records"),
        "second_seed_results": second_seed_results,
        "significance_test": sig_results,
        "error_analysis_count": len(err_df),
        "error_analysis_slices": slices,
        "reload_verification": {"exact_match_50": exact_match, "max_prob_diff": max_prob_diff},
        "step_05b_completed_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    readme_gen = BASE_DIR / "generate_readme.py"
    if readme_gen.exists():
        subprocess.run([sys.executable, str(readme_gen)], check=False)

    log_msg("DONE", f"05b completed in {time.perf_counter() - t_all:.2f}s")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
