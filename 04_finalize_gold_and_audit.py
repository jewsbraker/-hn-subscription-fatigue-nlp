import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, cohen_kappa_score

# ==============================================================================
# KONFIGURASI OTOMATIS (Folder ALP)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
MANIFEST_FILE = BASE_DIR / "pipeline_manifest.json"
VALID_LABELS = ["Dissatisfied", "Satisfied", "Resigned/Lock-in", "Neutral"]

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
    prefix = f"{ts}  {step_num} of {total_steps} {message:<62}"
    if status == "RUN":
        print(f"{prefix} [{CYAN}RUN{RESET}]")
    elif status == "OK":
        time_tag = f" in {elapsed:.2f}s" if elapsed is not None else ""
        print(f"{prefix} [{GREEN}OK{RESET}{time_tag}]")
    elif status == "WARN":
        print(f"{prefix} [{YELLOW}WARN{RESET}]")
    elif status == "ERROR":
        print(f"{prefix} [{RED}ERROR{RESET}]")


def normalize_label(raw_val: str) -> str:
    """Membersihkan typo ringan saat edit manual CSV agar tetap masuk ke 4 kelas resmi."""
    val = str(raw_val).strip()
    if not val or val.lower() == "nan":
        return ""
    for lbl in VALID_LABELS:
        if val.lower() == lbl.lower():
            return lbl
    if "lock" in val.lower() or "resign" in val.lower():
        return "Resigned/Lock-in"
    return val


def main():
    start_t = time.perf_counter()

    a1_path = BASE_DIR / "gold_300_annotator_1.csv"
    a2_path = BASE_DIR / "gold_300_annotator_2.csv"
    spot_path = BASE_DIR / "spotcheck_adjudication.csv"
    silver_path = BASE_DIR / "hn_subscription_fatigue_labeled.csv"

    for p in [a1_path, a2_path, spot_path, silver_path]:
        if not p.exists():
            print(f"{RED}File wajib tidak ditemukan: {p.name}{RESET}")
            sys.exit(1)

    print(f"\n{now_str()}  Running audit & dataset builder in: {BASE_DIR}\n")

    # STEP 1: Load & Hitung Inter-Annotator Agreement (Cohen's Kappa)
    t0 = time.perf_counter()
    log_step(1, 4, "START inter-annotator reliability check [cohen_kappa]", "RUN")
    a1_df = pd.read_csv(a1_path)
    a2_df = pd.read_csv(a2_path)
    spot_df = pd.read_csv(spot_path)
    silver_df = pd.read_csv(silver_path)

    kappa = cohen_kappa_score(a1_df["manual_label"], a2_df["manual_label"])
    log_step(1, 4, f"OK computed Cohen's kappa = {kappa:.4f}", "OK", time.perf_counter() - t0)

    # STEP 2: Terapkan Hasil Spot-Check ke Gold Standard 300 Baris
    t1 = time.perf_counter()
    log_step(2, 4, "START merge spotcheck_adjudication -> gold_300_final.csv", "RUN")
    spot_df["clean_final"] = spot_df["final_label"].apply(normalize_label)
    filled_count = (spot_df["clean_final"] != "").sum()
    unfilled_count = len(spot_df) - filled_count

    invalid_entries = spot_df[(spot_df["clean_final"] != "") & (~spot_df["clean_final"].isin(VALID_LABELS))]
    if not invalid_entries.empty:
        print(f"{RED}Ditemukan label tidak valid di spotcheck_adjudication.csv:{RESET}")
        print(invalid_entries[["post_id", "final_label"]])
        sys.exit(1)

    spot_map = dict(zip(spot_df["post_id"], spot_df["clean_final"]))
    gold_final = a1_df[["post_id", "text", "source_url"]].copy()
    gold_final["annotator_1"] = a1_df["manual_label"]
    gold_final["annotator_2"] = a2_df["manual_label"]

    resolved_labels = []
    for _, row in gold_final.iterrows():
        pid = row["post_id"]
        if pid in spot_map and spot_map[pid] != "":
            resolved_labels.append(spot_map[pid])
        else:
            resolved_labels.append(row["annotator_1"])
    gold_final["gold_label"] = resolved_labels

    gold_final_path = BASE_DIR / "gold_300_final.csv"
    gold_final.to_csv(gold_final_path, index=False, encoding="utf-8")
    log_step(
        2,
        4,
        f"OK materialized {gold_final_path.name} (spot-checked: {filled_count}/{len(spot_df)})",
        "OK",
        time.perf_counter() - t1,
    )

    # STEP 3: Audit Percentage Error Auto-Labeling terhadap Gold Standard 300
    t2 = time.perf_counter()
    log_step(3, 4, "START audit auto-label error rate vs gold_300_final", "RUN")
    audit_df = gold_final.merge(silver_df[["post_id", "label"]], on="post_id", how="inner")
    matches = int((audit_df["gold_label"] == audit_df["label"]).sum())
    accuracy = matches / len(audit_df) * 100.0
    error_rate = 100.0 - accuracy
    log_step(3, 4, f"OK error rate = {error_rate:.2f}% (acc = {accuracy:.2f}%)", "OK", time.perf_counter() - t2)

    # STEP 4: Bangun Dataset Seimbang Siap Training 4 Arsitektur Model
    t3 = time.perf_counter()
    log_step(4, 4, "START build balanced training table [hn_training_balanced.csv]", "RUN")
    silver_df = silver_df.merge(gold_final[["post_id", "gold_label"]], on="post_id", how="left")
    silver_df["final_train_label"] = silver_df["gold_label"].fillna(silver_df["label"])

    # Batasi kelas mayoritas (Neutral) maksimal 3.500 baris agar tidak menenggelamkan kelas minoritas
    neutral_pool = silver_df[silver_df["final_train_label"] == "Neutral"]
    df_neutral = neutral_pool.sample(n=min(3500, len(neutral_pool)), random_state=42)
    df_others = silver_df[silver_df["final_train_label"] != "Neutral"]

    df_balanced = pd.concat([df_neutral, df_others]).sample(frac=1, random_state=42).reset_index(drop=True)
    balanced_path = BASE_DIR / "hn_training_balanced.csv"
    df_balanced.to_csv(balanced_path, index=False, encoding="utf-8")

    # Perbarui pipeline_manifest.json
    manifest = {}
    if MANIFEST_FILE.exists():
        with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    manifest.update({
        "gold_final_dataset": gold_final_path.name,
        "training_balanced_dataset": balanced_path.name,
        "cohens_kappa": round(float(kappa), 4),
        "autolabel_accuracy_pct": round(float(accuracy), 2),
        "autolabel_error_rate_pct": round(float(error_rate), 2),
        "balanced_row_count": len(df_balanced),
        "balanced_class_distribution": df_balanced["final_train_label"].value_counts().to_dict(),
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    log_step(4, 4, f"OK materialized {balanced_path.name} ({len(df_balanced):,} rows)", "OK", time.perf_counter() - t3)

    # Banner Akhir Ala dbt
    warn_count = 1 if unfilled_count > 0 else 0
    banner_color = GREEN if unfilled_count == 0 else YELLOW
    dist_lines = "\n".join(
        [
            f"    - {lbl:<18}: {CYAN}{cnt:,} rows{RESET} ({cnt / len(df_balanced) * 100:.1f}%)"
            for lbl, cnt in df_balanced["final_train_label"].value_counts().items()
        ]
    )

    print(f"""
{banner_color}{BOLD}
  ██████╗  ██████╗ ███╗   ██╗███████╗    ██╗
  ██╔══██╗██╔═══██╗████╗  ██║██╔════╝    ██║
  ██║  ██║██║   ██║██╔██╗ ██║█████╗      ██║
  ██║  ██║██║   ██║██║╚██╗██║██╔══╝      ╚═╝
  ██████╔╝╚██████╔╝██║ ╚████║███████╗    ██╗
  ╚═════╝  ╚═════╝ ╚═╝  ╚═══╝╚══════╝    ╚═╝
{RESET}
{BOLD}Audit & Balanced Training Dataset built in {time.perf_counter() - start_t:.2f}s{RESET}

  • {BOLD}Inter-Annotator Cohen's κ{RESET} : {GREEN}{BOLD}{kappa:.4f}{RESET}
  • {BOLD}Spot-Check Filled{RESET}         : {CYAN}{filled_count}/{len(spot_df)} rows{RESET} (Unfilled: {unfilled_count})
  • {BOLD}Auto-Label Accuracy{RESET}       : {CYAN}{accuracy:.2f}%{RESET} ({matches}/{len(audit_df)} matched)
  • {BOLD}Auto-Label Error Rate{RESET}     : {YELLOW}{BOLD}{error_rate:.2f}%{RESET}
  • {BOLD}Gold Standard Table{RESET}       : {gold_final_path.name}
  • {BOLD}Training Table Ready{RESET}      : {GREEN}{balanced_path.name}{RESET} ({len(df_balanced):,} rows)

  {BOLD}Balanced Training Set Distribution:{RESET}
{dist_lines}

{BOLD}Classification Report (Auto-Label vs Gold 300):{RESET}
{classification_report(audit_df["gold_label"], audit_df["label"], zero_division=0)}
{banner_color}{BOLD}Done. PASS=1 WARN={warn_count} ERROR=0 SKIP=0 TOTAL=1{RESET}
""")


if __name__ == "__main__":
    main()