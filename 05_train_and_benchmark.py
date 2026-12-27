import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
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
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

# ==============================================================================
# KONFIGURASI PIPELINE
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
TRAIN_FILE = BASE_DIR / "hn_training_balanced.csv"
GOLD_FILE = BASE_DIR / "gold_300_final.csv"
MANIFEST_FILE = BASE_DIR / "pipeline_manifest.json"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

RESULTS_CSV = BASE_DIR / "model_benchmark_results.csv"
CM_PLOT_PATH = BASE_DIR / "model_confusion_matrices.png"

VALID_LABELS = ["Dissatisfied", "Satisfied", "Resigned/Lock-in", "Neutral"]
LABEL2ID = {lbl: i for i, lbl in enumerate(VALID_LABELS)}
ID2LABEL = {i: lbl for i, lbl in enumerate(VALID_LABELS)}

# Set False jika hanya ingin benchmark cepat (~15 detik) tanpa fine-tuning GPU
RUN_TRANSFORMER = True
TRANSFORMER_NAME = "distilroberta-base"  # Ringan & cepat untuk RTX 4050 6GB VRAM
EPOCHS = 3
BATCH_SIZE = 16
MAX_LEN = 192

GREEN = "\033[92m"
CYAN = "\033[96m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def now_str() -> str:
    return datetime.now().strftime("%H:%M:%S")


def log_step(step_num: int, total_steps: int, message: str, status: str = "RUN", elapsed: float | None = None):
    ts = f"{DIM}{now_str()}{RESET}"
    prefix = f"{ts}  {step_num} of {total_steps} {message:<62}"
    if status == "RUN":
        print(f"{prefix} [{CYAN}RUN{RESET}]")
    elif status == "OK":
        time_tag = f" in {elapsed:.2f}s" if elapsed is not None else ""
        print(f"{prefix} [{GREEN}OK{RESET}{time_tag}]")


def detect_text_and_label(df: pd.DataFrame, is_gold: bool = False) -> tuple[str, str]:
    cols_lower = {c.lower(): c for c in df.columns}
    text_col = next(
        (cols_lower[c] for c in ["text", "comment_text", "clean_text", "body"] if c in cols_lower),
        None,
    )
    if is_gold:
        label_col = next(
            (cols_lower[c] for c in ["final_gold_label", "stephen_label", "label"] if c in cols_lower),
            None,
        )
    else:
        label_col = next(
            (cols_lower[c] for c in ["label", "final_train_label", "auto_label"] if c in cols_lower),
            None,
        )
    if not text_col or not label_col:
        print(f"{RED}[ERROR] Kolom text/label tidak ditemukan. Tersedia: {list(df.columns)}{RESET}")
        sys.exit(1)
    return text_col, label_col


def train_and_eval_transformer(X_train, y_train, X_test, y_test):
    """Fine-tuning DistilRoBERTa di GPU (PyTorch) jika CUDA tersedia."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"    {CYAN}→ Training {TRANSFORMER_NAME} on {device}...{RESET}")

    tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_NAME)

    class HNDataset(Dataset):
        def __init__(self, texts, labels):
            self.encodings = tokenizer(
                list(texts),
                truncation=True,
                padding=True,
                max_length=MAX_LEN,
                return_tensors="pt",
            )
            self.labels = torch.tensor([LABEL2ID[l] for l in labels], dtype=torch.long)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            item = {k: v[idx] for k, v in self.encodings.items()}
            item["labels"] = self.labels[idx]
            return item

    train_ds = HNDataset(X_train, y_train)
    test_ds = HNDataset(X_test, y_test)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(
        TRANSFORMER_NAME,
        num_labels=len(VALID_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    t_start = time.perf_counter()
    model.train()
    for epoch in range(EPOCHS):
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()
        print(f"      Epoch {epoch+1}/{EPOCHS} - loss: {running_loss / len(train_loader):.4f}")

    train_time = time.perf_counter() - t_start

    # Inference pada Gold Test Set
    model.eval()
    preds = []
    t_inf = time.perf_counter()
    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            logits = model(**batch).logits
            preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())
    inf_ms = (time.perf_counter() - t_inf) / len(X_test) * 1000.0
    y_pred = [ID2LABEL[p] for p in preds]

    # Simpan model Transformer
    save_path = MODELS_DIR / "transformer_best"
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

    return y_pred, train_time, inf_ms


def main():
    start_t = time.perf_counter()
    if not TRAIN_FILE.exists() or not GOLD_FILE.exists():
        print(f"{RED}[ERROR] {TRAIN_FILE.name} atau {GOLD_FILE.name} tidak ditemukan. Jalankan Step 04 dulu.{RESET}")
        sys.exit(1)

    print(f"\n{now_str()}  Running Model Training & Benchmarking in: {BASE_DIR}\n")

    # STEP 1: Load Train & Gold Test Set
    t0 = time.perf_counter()
    log_step(1, 4, "START load balanced train & Gold 300 test sets", "RUN")
    train_df = pd.read_csv(TRAIN_FILE)
    gold_df = pd.read_csv(GOLD_FILE)

    tr_text, tr_label = detect_text_and_label(train_df, is_gold=False)
    gd_text, gd_label = detect_text_and_label(gold_df, is_gold=True)

    train_df = train_df.dropna(subset=[tr_text, tr_label])
    train_df = train_df[train_df[tr_label].isin(VALID_LABELS)].reset_index(drop=True)
    gold_df = gold_df.dropna(subset=[gd_text, gd_label])
    gold_df = gold_df[gold_df[gd_label].isin(VALID_LABELS)].reset_index(drop=True)

    X_train, y_train = train_df[tr_text].astype(str), train_df[tr_label].astype(str)
    X_test, y_test = gold_df[gd_text].astype(str), gold_df[gd_label].astype(str)
    log_step(1, 4, f"OK loaded train={len(X_train):,} rows, gold_test={len(X_test)} rows", "OK", time.perf_counter() - t0)

    # STEP 2: Train & Benchmark Classical ML Pipelines
    t1 = time.perf_counter()
    log_step(2, 4, "START train & evaluate classical NLP baselines", "RUN")

    pipelines = {
        "TF-IDF + Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "TF-IDF + Linear SVM": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=42), cv=3)),
        ]),
        "TF-IDF + Random Forest": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42)),
        ]),
    }

    results = []
    confusion_matrices = {}
    best_model_name = None
    best_macro_f1 = -1.0

    for name, pipe in pipelines.items():
        mt0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_sec = time.perf_counter() - mt0

        it0 = time.perf_counter()
        y_pred = pipe.predict(X_test)
        inf_ms = (time.perf_counter() - it0) / len(X_test) * 1000.0

        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, labels=VALID_LABELS, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_test, y_pred, labels=VALID_LABELS, average="weighted", zero_division=0)

        results.append({
            "Model": name,
            "Accuracy": round(acc * 100, 2),
            "Macro_F1": round(macro_f1 * 100, 2),
            "Weighted_F1": round(weighted_f1 * 100, 2),
            "Train_Time_s": round(train_sec, 2),
            "Latency_ms_per_sample": round(inf_ms, 3),
        })
        confusion_matrices[name] = confusion_matrix(y_test, y_pred, labels=VALID_LABELS)

        # Simpan model sklearn
        safe_name = name.lower().replace(" ", "_").replace("+", "plus").replace("-", "")
        joblib.dump(pipe, MODELS_DIR / f"{safe_name}.joblib")

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_model_name = name

        print(f"    {GREEN}✓{RESET} {name:<30} | Acc: {acc*100:5.2f}% | Macro F1: {macro_f1*100:5.2f}% | Weighted F1: {weighted_f1*100:5.2f}%")

    log_step(2, 4, "OK classical baselines trained & saved to models/", "OK", time.perf_counter() - t1)

    # STEP 3: Fine-Tuning Transformer (Opsional jika RUN_TRANSFORMER = True)
    t2 = time.perf_counter()
    log_step(3, 4, f"START Transformer benchmark [{TRANSFORMER_NAME}]", "RUN")
    if RUN_TRANSFORMER:
        try:
            y_pred_tr, tr_sec, tr_inf_ms = train_and_eval_transformer(X_train, y_train, X_test, y_test)
            acc = accuracy_score(y_test, y_pred_tr)
            macro_f1 = f1_score(y_test, y_pred_tr, labels=VALID_LABELS, average="macro", zero_division=0)
            weighted_f1 = f1_score(y_test, y_pred_tr, labels=VALID_LABELS, average="weighted", zero_division=0)

            tr_label = f"Transformer ({TRANSFORMER_NAME})"
            results.append({
                "Model": tr_label,
                "Accuracy": round(acc * 100, 2),
                "Macro_F1": round(macro_f1 * 100, 2),
                "Weighted_F1": round(weighted_f1 * 100, 2),
                "Train_Time_s": round(tr_sec, 2),
                "Latency_ms_per_sample": round(tr_inf_ms, 3),
            })
            confusion_matrices[tr_label] = confusion_matrix(y_test, y_pred_tr, labels=VALID_LABELS)
            if macro_f1 > best_macro_f1:
                best_macro_f1 = macro_f1
                best_model_name = tr_label
            print(f"    {GREEN}✓{RESET} {tr_label:<30} | Acc: {acc*100:5.2f}% | Macro F1: {macro_f1*100:5.2f}% | Weighted F1: {weighted_f1*100:5.2f}%")
        except Exception as e:
            print(f"    {YELLOW}[SKIP] Transformer gagal dijalankan ({e}). Melanjutkan dengan hasil klasik.{RESET}")
    else:
        print(f"    {YELLOW}[SKIP] RUN_TRANSFORMER=False.{RESET}")
    log_step(3, 4, "OK Transformer step completed", "OK", time.perf_counter() - t2)

    # STEP 4: Export Hasil Tabel, Confusion Matrix Plot & Update Manifest
    t3 = time.perf_counter()
    log_step(4, 4, "START save benchmark CSV, plots & pipeline_manifest.json", "RUN")

    res_df = pd.DataFrame(results).sort_values(by="Macro_F1", ascending=False).reset_index(drop=True)
    res_df.to_csv(RESULTS_CSV, index=False)

    # Plot semua Confusion Matrix dalam 1 figure rapi
    n_models = len(confusion_matrices)
    cols = 2
    rows = (n_models + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(12, 5 * rows), dpi=200)
    axes = np.array(axes).flatten()

    short_labels = ["Dissat", "Satis", "Resign", "Neutr"]
    for idx, (m_name, cm) in enumerate(confusion_matrices.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=short_labels,
            yticklabels=short_labels,
            ax=axes[idx],
            cbar=False,
        )
        axes[idx].set_title(m_name, fontsize=11, fontweight="bold")
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("Gold Standard")

    for j in range(idx + 1, len(axes)):
        axes[j].axis("off")

    plt.suptitle("Model Confusion Matrices on Gold-300 Test Set", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(CM_PLOT_PATH, dpi=200, bbox_inches="tight")
    plt.close()

    # Update manifest
    manifest = {}
    if MANIFEST_FILE.exists():
        with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    manifest.update({
        "best_model": best_model_name,
        "best_macro_f1_pct": round(best_macro_f1 * 100, 2),
        "benchmark_results": results,
        "step_05_completed_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    log_step(4, 4, f"OK saved {RESULTS_CSV.name} & {CM_PLOT_PATH.name}", "OK", time.perf_counter() - t3)

    print(f"""
{GREEN}{BOLD}
  ██████╗  ██████╗ ███╗   ██╗███████╗    ██╗
  ██╔══██╗██╔═══██╗████╗  ██║██╔════╝    ██║
  ██║  ██║██║   ██║██╔██╗ ██║█████╗      ██║
  ██║  ██║██║   ██║██║╚██╗██║██╔══╝      ╚═╝
  ██████╔╝╚██████╔╝██║ ╚████║███████╗    ██╗
  ╚═════╝  ╚═════╝ ╚═╝  ╚═══╝╚══════╝    ╚═╝
{RESET}
{BOLD}Benchmarking completed in {time.perf_counter() - start_t:.2f}s{RESET}

{res_df.to_string(index=False)}

  • {BOLD}Best Model (by Macro F1){RESET} : {GREEN}{BOLD}{best_model_name} ({best_macro_f1*100:.2f}%){RESET}
  • {BOLD}Saved Models Directory{RESET}   : {CYAN}{MODELS_DIR.name}/{RESET}
  • {BOLD}Benchmark Table{RESET}          : {GREEN}{RESULTS_CSV.name}{RESET}
  • {BOLD}Confusion Matrix Figure{RESET}  : {GREEN}{CM_PLOT_PATH.name}{RESET}
""")


if __name__ == "__main__":
    main()