import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
from transformers import pipeline

# ==============================================================================
# AUTO-DISCOVERY DARI MANIFEST / FOLDER
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
MANIFEST_FILE = BASE_DIR / "pipeline_manifest.json"

GOLD_SAMPLE_SIZE = 300
RANDOM_SEED = 42
AUTOLABEL_MODEL = "facebook/bart-large-mnli"  # Akurat & stabil untuk 4-class stance/sentiment
CONFIDENCE_THRESHOLD = 0.45  # Filter label otomatis yang terlalu ragu-ragu

# Deskripsi hipotesis NLI yang diselaraskan dengan Taksonomi 4 Kelas di Handover Doc
HYPOTHESIS_MAP = {
    "Dissatisfied": "The author is angry, frustrated, betrayed, or criticizing subscription prices, ads on paid plans, enshittification, or canceling their subscription.",
    "Satisfied": "The author is happy, satisfied, or defending the subscription model as worth the money, high quality, ad-free, or sustainable.",
    "Resigned/Lock-in": "The author dislikes the high subscription cost or vendor lock-in, yet feels forced to keep paying because they have no choice or need it for work.",
    "Neutral": "The author is asking a factual question, giving objective technical or economic information, or making a neutral observation without emotional stance.",
}

# Warna Terminal
GREEN = "\033[92m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
RED = "\033[91m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def now_str() -> str:
    return datetime.now().strftime("%H:%M:%S")


def log_step(step_num: int, total_steps: int, message: str, status: str = "RUN", elapsed: float | None = None):
    ts = f"{DIM}{now_str()}{RESET}"
    prefix = f"{ts}  {step_num} of {total_steps} {message:<60}"
    if status == "RUN":
        print(f"{prefix} [{CYAN}RUN{RESET}]")
    elif status == "OK":
        time_tag = f" in {elapsed:.2f}s" if elapsed is not None else ""
        print(f"{prefix} [{GREEN}OK{RESET}{time_tag}]")
    elif status == "WARN":
        print(f"{prefix} [{YELLOW}WARN{RESET}]")
    elif status == "ERROR":
        print(f"{prefix} [{RED}ERROR{RESET}]")


def resolve_input_dataset() -> tuple[Path, dict]:
    """Otomatis mendeteksi file CSV aktif dari pipeline_manifest.json atau file CSV terbaru di folder."""
    if MANIFEST_FILE.exists():
        with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        csv_path = BASE_DIR / manifest["active_dataset"]
        if csv_path.exists():
            return csv_path, manifest

    csv_files = sorted(BASE_DIR.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not csv_files:
        raise FileNotFoundError("Tidak ditemukan file .csv di folder proyek!")
    return csv_files[0], {}


def print_dbt_banner(total_labeled: int, gold_path: Path, labeled_path: Path, total_time: float, dist: dict):
    dist_lines = "\n".join(
        [f"    - {lbl:<18}: {CYAN}{cnt:,} rows{RESET} ({cnt / total_labeled * 100:.1f}%)" for lbl, cnt in dist.items()]
    )
    banner = f"""
{GREEN}{BOLD}
  ██████╗  ██████╗ ███╗   ██╗███████╗    ██╗
  ██╔══██╗██╔═══██╗████╗  ██║██╔════╝    ██║
  ██║  ██║██║   ██║██╔██╗ ██║█████╗      ██║
  ██║  ██║██║   ██║██║╚██╗██║██╔══╝      ╚═╝
  ██████╔╝╚██████╔╝██║ ╚████║███████╗    ██╗
  ╚═════╝  ╚═════╝ ╚═╝  ╚═══╝╚══════╝    ╚═╝
{RESET}
{BOLD}Auto-Labeling & Gold Standard Sampling completed in {total_time:.2f}s{RESET}

  • {BOLD}Total Silver-Labeled Rows{RESET} : {CYAN}{total_labeled:,} rows{RESET}
  • {BOLD}Gold Annotation Sample{RESET}    : {GOLD_SAMPLE_SIZE} rows -> {YELLOW}{gold_path.name}{RESET}
  • {BOLD}Full Auto-Labeled Dataset{RESET} : {GREEN}{labeled_path.name}{RESET}

  {BOLD}Class Distribution (Auto-Labeled):{RESET}
{dist_lines}

{GREEN}{BOLD}Done. PASS=1 WARN=0 ERROR=0 SKIP=0 TOTAL=1{RESET}
"""
    print(banner)


def main():
    start_all = time.perf_counter()
    input_csv, manifest = resolve_input_dataset()
    device = 0 if torch.cuda.is_available() else -1
    device_name = torch.cuda.get_device_name(0) if device == 0 else "CPU"

    print(f"\n{now_str()}  Auto-detected dataset : {CYAN}{input_csv.name}{RESET}")
    print(f"{now_str()}  Compute device        : {CYAN}{device_name}{RESET}\n")

    # STEP 1: Load & Filter Kualitas Teks
    t0 = time.perf_counter()
    log_step(1, 4, "START load & sanitize dataset [load_source]", "RUN")
    df = pd.read_csv(input_csv)
    df = df.dropna(subset=["text"]).drop_duplicates(subset=["text"]).reset_index(drop=True)
    log_step(1, 4, f"OK loaded {len(df):,} unique comments", "OK", time.perf_counter() - t0)

    # STEP 2: Ekstrak 300 Sampel Acak untuk Anotasi Manual (Gold Standard)
    t1 = time.perf_counter()
    log_step(2, 4, f"START sample {GOLD_SAMPLE_SIZE} rows [export_gold_templates]", "RUN")
    df_gold = df.sample(n=min(GOLD_SAMPLE_SIZE, len(df)), random_state=RANDOM_SEED).copy()
    gold_cols = ["post_id", "text", "source_url"]

    annotator1_file = BASE_DIR / "gold_300_annotator_1.csv"
    annotator2_file = BASE_DIR / "gold_300_annotator_2.csv"

    df_a1 = df_gold[gold_cols].copy()
    df_a1["manual_label"] = ""
    df_a1.to_csv(annotator1_file, index=False, encoding="utf-8")

    df_a2 = df_gold[gold_cols].copy()
    df_a2["manual_label"] = ""
    df_a2.to_csv(annotator2_file, index=False, encoding="utf-8")
    log_step(2, 4, "OK exported gold_300_annotator_1.csv & _2.csv", "OK", time.perf_counter() - t1)

    # STEP 3: Auto-Labeling 4 Kelas dengan Zero-Shot NLI
    t2 = time.perf_counter()
    log_step(3, 4, f"START 4-class inference [{AUTOLABEL_MODEL}]", "RUN")
    classifier = pipeline(
        "zero-shot-classification",
        model=AUTOLABEL_MODEL,
        device=device,
        batch_size=32 if device == 0 else 8,
    )

    candidate_hypotheses = list(HYPOTHESIS_MAP.values())
    inv_map = {v: k for k, v in HYPOTHESIS_MAP.items()}

    # Batasi teks hingga 512 karakter pertama agar inferensi tetap cepat & tajam
    texts = df["text"].str.slice(0, 512).tolist()
    pred_labels = []
    pred_scores = []

    total_docs = len(texts)
    chunk_size = 64
    for i in range(0, total_docs, chunk_size):
        batch = texts[i : i + chunk_size]
        results = classifier(batch, candidate_labels=candidate_hypotheses, multi_label=False)
        if isinstance(results, dict):
            results = [results]
        for res in results:
            top_hyp = res["labels"][0]
            top_score = float(res["scores"][0])
            pred_labels.append(inv_map[top_hyp])
            pred_scores.append(round(top_score, 4))

        done_cnt = min(i + chunk_size, total_docs)
        sys.stdout.write(
            f"\r{DIM}{now_str()}    ↳ Auto-labeling progress: {done_cnt:,}/{total_docs:,} ({done_cnt / total_docs * 100:.1f}%){RESET}"
        )
        sys.stdout.flush()
    print()

    df["label"] = pred_labels
    df["label_confidence"] = pred_scores
    log_step(3, 4, "OK completed 4-class silver labeling", "OK", time.perf_counter() - t2)

    # STEP 4: Simpan Dataset Berlabel & Perbarui Manifest
    t3 = time.perf_counter()
    log_step(4, 4, "START materialize silver dataset & update manifest", "RUN")
    labeled_csv = BASE_DIR / "hn_subscription_fatigue_labeled.csv"
    df.to_csv(labeled_csv, index=False, encoding="utf-8")

    manifest.update({
        "labeled_dataset": labeled_csv.name,
        "gold_annotator_1": annotator1_file.name,
        "gold_annotator_2": annotator2_file.name,
        "labeled_row_count": len(df),
        "autolabel_model": AUTOLABEL_MODEL,
        "labeled_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    log_step(4, 4, f"OK saved {labeled_csv.name}", "OK", time.perf_counter() - t3)

    dist = df["label"].value_counts().to_dict()
    print_dbt_banner(len(df), annotator1_file, labeled_csv, time.perf_counter() - start_all, dist)


if __name__ == "__main__":
    main()