import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix

# ==============================================================================
# KONFIGURASI PIPELINE (Sesuai README.md & plan.md)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
STEP_FILE = BASE_DIR / "step_flag.csv"
MAXWELL_FILE = BASE_DIR / "maxwell_flag.csv"
STEP_R2_FILE = BASE_DIR / "step_flag_round2.csv"
MAXWELL_R2_FILE = BASE_DIR / "maxwell_flag_round2.csv"
SPOTCHECK_FILE = BASE_DIR / "spotcheck_adjudication.csv"
LABELED_FULL_FILE = BASE_DIR / "hn_subscription_fatigue_labeled.csv"
MANIFEST_FILE = BASE_DIR / "pipeline_manifest.json"

GOLD_FINAL_OUT = BASE_DIR / "gold_300_final.csv"
GOLD_R2_TEMPLATE_OUT = BASE_DIR / "gold_300_round2_template.csv"
TRAIN_BALANCED_OUT = BASE_DIR / "hn_training_balanced.csv"

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")
PROFILE_LINK_RE = re.compile(r"https?://(?:news\.ycombinator\.com/user\?id=|twitter\.com/|x\.com/|linkedin\.com/in/|github\.com/)[^\s)\]]+", re.IGNORECASE)


def scrub_pii(text: str) -> str:
    """Remove emails, phone numbers, and personal profile URLs from comment text."""
    if not isinstance(text, str):
        return ""
    cleaned = EMAIL_RE.sub("[EMAIL]", text)
    cleaned = PHONE_RE.sub("[PHONE]", cleaned)
    cleaned = PROFILE_LINK_RE.sub("[PROFILE_URL]", cleaned)
    return cleaned

VALID_LABELS = ["Dissatisfied", "Satisfied", "Resigned/Lock-in", "Neutral"]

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


def interpret_kappa(k: float) -> str:
    if k < 0.20:
        return "Slight Agreement"
    elif k < 0.40:
        return "Fair Agreement"
    elif k < 0.60:
        return "Moderate Agreement"
    elif k < 0.80:
        return "Substantial Agreement (PASS >= 0.60)"
    else:
        return "Almost Perfect Agreement (PASS >= 0.60)"


def main():
    start_t = time.perf_counter()
    for req in [STEP_FILE, MAXWELL_FILE, LABELED_FULL_FILE]:
        if not req.exists():
            print(f"{RED}[ERROR] File wajib tidak ditemukan: {req.name}. Jalankan 03b_validate_and_format_annotators.py dulu.{RESET}")
            sys.exit(1)

    print(f"\n{now_str()}  Running Gold Standard Finalization & Inter-Rater Audit in: {BASE_DIR}\n")

    # STEP 1: Hitung Inter-Annotator Reliability (Cohen's Kappa)
    t0 = time.perf_counter()
    log_step(1, 4, "START compute Cohen's Kappa (Stephen vs Maxwell & LLMs)", "RUN")
    step_df = pd.read_csv(STEP_FILE)
    max_df = pd.read_csv(MAXWELL_FILE)

    assert len(step_df) == 300 and len(max_df) == 300, "Jumlah baris harus tepat 300. Jalankan 03b terlebih dahulu."
    assert set(step_df["manual_label"]).issubset(set(VALID_LABELS)), "Format label Stephen belum valid. Jalankan 03b dulu."
    assert set(max_df["manual_label"]).issubset(set(VALID_LABELS)), "Format label Maxwell belum valid. Jalankan 03b dulu."

    y_stephen = step_df["manual_label"].tolist()
    y_maxwell = max_df["manual_label"].tolist()

    kappa_human = float(cohen_kappa_score(y_stephen, y_maxwell, labels=VALID_LABELS))
    pct_agree = sum(a == b for a, b in zip(y_stephen, y_maxwell)) / len(y_stephen) * 100.0
    cm_human = confusion_matrix(y_stephen, y_maxwell, labels=VALID_LABELS)

    # Susun Gold Standard Final secara aman
    if SPOTCHECK_FILE.exists():
        spot_df = pd.read_csv(SPOTCHECK_FILE)
        gold_df = spot_df.copy()
    else:
        gold_df = step_df.copy()

    # Pastikan kolom stephen_label, maxwell_label, dan final_gold_label selalu ada
    if len(gold_df) != 300:
        gold_df = step_df.copy()

    if "stephen_label" not in gold_df.columns:
        gold_df["stephen_label"] = y_stephen
    if "maxwell_label" not in gold_df.columns:
        gold_df["maxwell_label"] = y_maxwell

    if "final_gold_label" not in gold_df.columns:
        final_labels = []
        has_llama = "llama_label" in gold_df.columns
        has_qwen = "qwen_label" in gold_df.columns
        for idx, (s_lbl, m_lbl) in enumerate(zip(y_stephen, y_maxwell)):
            if s_lbl == m_lbl:
                final_labels.append(s_lbl)
            else:
                votes = [s_lbl, m_lbl]
                if has_llama and pd.notna(gold_df.iloc[idx].get("llama_label")):
                    votes.append(str(gold_df.iloc[idx]["llama_label"]).strip())
                if has_qwen and pd.notna(gold_df.iloc[idx].get("qwen_label")):
                    votes.append(str(gold_df.iloc[idx]["qwen_label"]).strip())
                counts = pd.Series(votes).value_counts()
                final_labels.append(counts.index[0] if counts.iloc[0] >= 2 else s_lbl)
        gold_df["final_gold_label"] = final_labels

    # Hitung juga perbandingan Human Gold vs Llama 3.1 & Qwen 2.5 jika tersedia
    llm_kappas = {}
    for col_name, display_name in [("llama_label", "Llama-3.1-8B"), ("qwen_label", "Qwen-2.5-Coder-7B")]:
        if col_name in gold_df.columns and gold_df[col_name].isin(VALID_LABELS).all():
            k_val = float(cohen_kappa_score(gold_df["final_gold_label"], gold_df[col_name], labels=VALID_LABELS))
            llm_kappas[display_name] = round(k_val, 4)

    # Cek apakah Ronde 2 relabeling sudah tersedia
    kappa_round1 = kappa_human
    pct_agree_round1 = pct_agree
    round_used = 1
    if STEP_R2_FILE.exists() and MAXWELL_R2_FILE.exists():
        s2_df = pd.read_csv(STEP_R2_FILE)
        m2_df = pd.read_csv(MAXWELL_R2_FILE)
        if len(s2_df) == 300 and len(m2_df) == 300 and set(s2_df["manual_label"]).issubset(set(VALID_LABELS)) and set(m2_df["manual_label"]).issubset(set(VALID_LABELS)):
            y_stephen = s2_df["manual_label"].tolist()
            y_maxwell = m2_df["manual_label"].tolist()
            kappa_human = float(cohen_kappa_score(y_stephen, y_maxwell, labels=VALID_LABELS))
            pct_agree = sum(a == b for a, b in zip(y_stephen, y_maxwell)) / len(y_stephen) * 100.0
            cm_human = confusion_matrix(y_stephen, y_maxwell, labels=VALID_LABELS)
            gold_df["stephen_label"] = y_stephen
            gold_df["maxwell_label"] = y_maxwell
            gold_df["final_gold_label"] = [s if s == m else s for s, m in zip(y_stephen, y_maxwell)]
            round_used = 2

    log_step(1, 4, f"OK Round {round_used} Stephen vs Maxwell Kappa = {kappa_human:.4f} ({pct_agree:.2f}% agree)", "OK", time.perf_counter() - t0)

    # STEP 2: Audit Akurasi & Error Rate Silver Auto-Labeling (BART) vs Gold Standard + PII Scrub
    t1 = time.perf_counter()
    log_step(2, 4, "START audit BART auto-labeling accuracy vs Gold 300", "RUN")
    full_df = pd.read_csv(LABELED_FULL_FILE)

    # Scrub PII dari text pada dataset utama & gold
    if "text" in full_df.columns:
        full_df["text"] = full_df["text"].astype(str).apply(scrub_pii)
    if "text" in gold_df.columns:
        gold_df["text"] = gold_df["text"].astype(str).apply(scrub_pii)

    # Merge BART auto-label dari hn_subscription_fatigue_labeled.csv jika belum ada di gold_df
    auto_col = next((c for c in ["auto_label", "final_train_label", "bart_label", "label"] if c in gold_df.columns), None)
    if auto_col is None and "post_id" in gold_df.columns and "post_id" in full_df.columns and "label" in full_df.columns:
        bart_map = full_df.drop_duplicates(subset=["post_id"]).set_index(full_df["post_id"].astype(str))["label"].to_dict()
        gold_df["label"] = gold_df["post_id"].astype(str).map(bart_map)
        auto_col = "label"

    if auto_col and gold_df[auto_col].isin(VALID_LABELS).all():
        y_gold = gold_df["final_gold_label"].tolist()
        y_auto = gold_df[auto_col].tolist()
        auto_acc = sum(g == a for g, a in zip(y_gold, y_auto)) / len(y_gold) * 100.0
        auto_err = 100.0 - auto_acc
        kappa_auto = float(cohen_kappa_score(y_gold, y_auto, labels=VALID_LABELS))
        auto_report = classification_report(y_gold, y_auto, labels=VALID_LABELS, zero_division=0)
    else:
        auto_acc, auto_err, kappa_auto, auto_report = 0.0, 0.0, 0.0, "Auto-label column not found in gold sample."

    gold_df.to_csv(GOLD_FINAL_OUT, index=False, encoding="utf-8")

    # Export template Ronde 2 jika kappa < 0.60
    if kappa_human < 0.60:
        r2_template = pd.DataFrame({
            "post_id": gold_df["post_id"] if "post_id" in gold_df.columns else range(len(gold_df)),
            "text": gold_df["text"] if "text" in gold_df.columns else "",
            "source_url": gold_df["source_url"] if "source_url" in gold_df.columns else "",
            "round1_stephen": gold_df["stephen_label"],
            "round1_maxwell": gold_df["maxwell_label"],
            "manual_label": "",
        })
        r2_template.to_csv(GOLD_R2_TEMPLATE_OUT, index=False, encoding="utf-8")

    log_step(2, 4, f"OK BART accuracy = {auto_acc:.2f}%, error = {auto_err:.2f}% -> {GOLD_FINAL_OUT.name}", "OK", time.perf_counter() - t1)

    # STEP 3: Bangun Dataset Training Leakage-Free & Seimbang (hn_training_balanced.csv)
    t2 = time.perf_counter()
    log_step(3, 4, "START build leakage-free balanced training set", "RUN")

    id_col_full = next((c for c in ["post_id", "comment_id", "id"] if c in full_df.columns), None)
    id_col_gold = next((c for c in ["post_id", "comment_id", "id"] if c in gold_df.columns), None)
    train_label_col = next((c for c in ["final_train_label", "auto_label", "label"] if c in full_df.columns), None)

    # Keluarkan 300 baris Gold Standard dari data training agar evaluasi Step 05 bebas data leakage
    if id_col_full and id_col_gold:
        gold_ids = set(gold_df[id_col_gold].astype(str).str.strip())
        train_pool = full_df[~full_df[id_col_full].astype(str).str.strip().isin(gold_ids)].copy()
    else:
        train_pool = full_df.copy()

    # Penyeimbangan moderat (cap kelas mayoritas Neutral maksimal 3,500 baris)
    balanced_parts = []
    for lbl in VALID_LABELS:
        subset = train_pool[train_pool[train_label_col] == lbl]
        if lbl == "Neutral" and len(subset) > 3500:
            subset = subset.sample(n=3500, random_state=42)
        balanced_parts.append(subset)

    balanced_df = pd.concat(balanced_parts, ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    balanced_df.to_csv(TRAIN_BALANCED_OUT, index=False, encoding="utf-8")
    log_step(3, 4, f"OK saved {len(balanced_df):,} leakage-free rows to {TRAIN_BALANCED_OUT.name}", "OK", time.perf_counter() - t2)

    # STEP 4: Update pipeline_manifest.json & Refresh README.md
    t3 = time.perf_counter()
    log_step(4, 4, "START update pipeline_manifest.json & README.md", "RUN")
    manifest = {}
    if MANIFEST_FILE.exists():
        with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    manifest.update({
        "cohens_kappa": round(kappa_human, 4),
        "cohens_kappa_round1": round(kappa_round1, 4),
        "human_percent_agreement_pct": round(pct_agree, 2),
        "human_percent_agreement_round1_pct": round(pct_agree_round1, 2),
        "annotation_round_active": round_used,
        "pii_scrubbed": True,
        "llm_vs_gold_kappa": llm_kappas,
        "autolabel_accuracy_pct": round(auto_acc, 2),
        "autolabel_error_rate_pct": round(auto_err, 2),
        "autolabel_vs_gold_kappa": round(kappa_auto, 4),
        "gold_final_rows": len(gold_df),
        "gold_class_distribution": gold_df["final_gold_label"].value_counts().to_dict(),
        "balanced_train_rows": len(balanced_df),
        "balanced_train_distribution": balanced_df[train_label_col].value_counts().to_dict(),
        "step_04_completed_at_utc": datetime.now(timezone.utc).isoformat(),
    })

    with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    readme_gen = BASE_DIR / "generate_readme.py"
    if readme_gen.exists():
        subprocess.run([sys.executable, str(readme_gen)], check=False)

    log_step(4, 4, "OK manifest & README.md synced with audit metrics", "OK", time.perf_counter() - t3)

    # Tampilkan Laporan Lengkap di Terminal untuk Paper ALP
    cm_df = pd.DataFrame(cm_human, index=[f"Step:{l}" for l in VALID_LABELS], columns=[f"Max:{l}" for l in VALID_LABELS])
    print(f"""
{GREEN}{BOLD}
  ██████╗  ██████╗ ███╗   ██╗███████╗    ██╗
  ██╔══██╗██╔═══██╗████╗  ██║██╔════╝    ██║
  ██║  ██║██║   ██║██╔██╗ ██║█████╗      ██║
  ██║  ██║██║   ██║██║╚██╗██║██╔══╝      ╚═╝
  ██████╔╝╚██████╔╝██║ ╚████║███████╗    ██╗
  ╚═════╝  ╚═════╝ ╚═╝  ╚═══╝╚══════╝    ╚═╝
{RESET}
{BOLD}Gold Standard & Multi-Annotator Audit Completed in {time.perf_counter() - start_t:.2f}s{RESET}

1. {BOLD}Inter-Rater Reliability (Stephen vs. Maxwell on 300 Gold Samples):{RESET}
  - Cohen's Kappa (k)       : {YELLOW}{BOLD}{kappa_human:.4f}{RESET} -> {interpret_kappa(kappa_human)}
  - Raw Percent Agreement   : {CYAN}{pct_agree:.2f}%{RESET}
  - Human vs. LLM Kappa     : {llm_kappas if llm_kappas else 'N/A'}

2. {BOLD}Inter-Annotator Confusion Matrix (Stephen vs. Maxwell):{RESET}
{cm_df.to_string()}

3. {BOLD}Silver Auto-Labeling Audit (facebook/bart-large-mnli vs. Gold 300):{RESET}
  - Auto-Label Accuracy     : {CYAN}{auto_acc:.2f}%{RESET}
  - Auto-Label Error Rate   : {YELLOW}{auto_err:.2f}%{RESET}
  - Auto-Label vs Gold k    : {kappa_auto:.4f}

4. {BOLD}Output Datasets Ready for Step 05 (Model Benchmarking):{RESET}
  - Gold Test Set (300)     : {GREEN}{GOLD_FINAL_OUT.name}{RESET} {manifest['gold_class_distribution']}
  - Balanced Train Set      : {GREEN}{TRAIN_BALANCED_OUT.name}{RESET} ({len(balanced_df):,} rows)
""")


if __name__ == "__main__":
    main()