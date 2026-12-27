import csv
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

# ==============================================================================
# KONFIGURASI & SCHEMA CONTRACT (Sesuai README.md & plan.md)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
STEP_FILE = BASE_DIR / "step_flag.csv"
MAXWELL_FILE = BASE_DIR / "maxwell_flag.csv"

TEMPLATE_1 = BASE_DIR / "gold_300_annotator_1.csv"
TEMPLATE_2 = BASE_DIR / "gold_300_annotator_2.csv"
SPOTCHECK_FILE = BASE_DIR / "spotcheck_adjudication.csv"

VALID_LABELS = ["Dissatisfied", "Satisfied", "Resigned/Lock-in", "Neutral"]

# Pemetaan variasi penulisan manusia/Excel ke 4 kelas baku
LABEL_ALIASES = {
    "dissatisfied": "Dissatisfied",
    "dissatisfy": "Dissatisfied",
    "negative": "Dissatisfied",
    "neg": "Dissatisfied",
    "1": "Dissatisfied",
    "satisfied": "Satisfied",
    "satisfy": "Satisfied",
    "positive": "Satisfied",
    "pos": "Satisfied",
    "2": "Satisfied",
    "resigned/lock-in": "Resigned/Lock-in",
    "resigned/lockin": "Resigned/Lock-in",
    "resigned / lock-in": "Resigned/Lock-in",
    "resigned / lock in": "Resigned/Lock-in",
    "resigned": "Resigned/Lock-in",
    "lock-in": "Resigned/Lock-in",
    "lockin": "Resigned/Lock-in",
    "lock in": "Resigned/Lock-in",
    "3": "Resigned/Lock-in",
    "neutral": "Neutral",
    "neu": "Neutral",
    "netral": "Neutral",
    "4": "Neutral",
    "0": "Neutral",
}

GREEN = "\033[92m"
CYAN = "\033[96m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def now_str() -> str:
    return datetime.now().strftime("%H:%M:%S")


def read_csv_smart(path: Path) -> pd.DataFrame:
    """Membaca CSV dengan deteksi otomatis pemisah koma (,) atau titik koma (;) dari Excel Indonesia."""
    if not path.exists():
        print(f"{RED}[ERROR] File tidak ditemukan: {path.name}{RESET}")
        sys.exit(1)

    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        sample = f.read(4096)

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        sep = dialect.delimiter
    except Exception:
        sep = ";" if sample.count(";") > sample.count(",") else ","

    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig", dtype=str)
    # Bersihkan nama kolom dari spasi tersembunyi
    df.columns = [c.strip() for c in df.columns]
    return df


def normalize_label(raw_val) -> tuple[str | None, bool]:
    """Mengembalikan (label_baku, apakah_diperbaiki_otomatis)."""
    if pd.isna(raw_val):
        return None, False
    cleaned = re.sub(r"\s+", " ", str(raw_val).strip())
    if cleaned == "" or cleaned.lower() in {"nan", "none", "null", "tbd", "-"}:
        return None, False
    if cleaned in VALID_LABELS:
        return cleaned, False
    mapped = LABEL_ALIASES.get(cleaned.lower())
    if mapped:
        return mapped, True
    return None, False


def detect_label_column(df: pd.DataFrame, file_label: str) -> str:
    """Mencari kolom label manual yang diisi oleh anotator."""
    priority_candidates = [
        "manual_label",
        "human_label",
        "annotator_label",
        "label",
        "stance",
        "flag",
        "sentiment",
    ]
    lower_map = {c.lower(): c for c in df.columns}
    for cand in priority_candidates:
        if cand in lower_map:
            col = lower_map[cand]
            # Pastikan bukan kolom auto_label / llm_label bawaan
            if "auto" not in col.lower() and "llama" not in col.lower() and "qwen" not in col.lower():
                return col

    # Fallback: ambil kolom terakhir yang bukan teks/id
    non_meta = [c for c in df.columns if c.lower() not in {"post_id", "id", "comment_id", "text", "comment_text", "clean_text", "author_id"}]
    if non_meta:
        return non_meta[-1]

    print(f"{RED}[ERROR] Tidak dapat mendeteksi kolom label di {file_label}. Kolom: {list(df.columns)}{RESET}")
    sys.exit(1)


def detect_id_column(df: pd.DataFrame) -> str | None:
    for cand in ["post_id", "comment_id", "id"]:
        for c in df.columns:
            if c.lower() == cand:
                return c
    return None


def validate_and_clean_file(path: Path, annotator_name: str, ref_df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    df = read_csv_smart(path)
    label_col = detect_label_column(df, path.name)
    id_col = detect_id_column(df)

    # Jika jumlah baris > 300 karena ada baris kosong di bawah dari Excel, buang baris yang semua kolomnya NaN
    df = df.dropna(how="all").reset_index(drop=True)

    fixed_count = 0
    invalid_rows = []
    normalized_values = []

    for idx, val in enumerate(df[label_col]):
        norm, was_fixed = normalize_label(val)
        if norm is None:
            invalid_rows.append((idx + 2, val))  # +2 untuk nomor baris Excel (1-based + header)
            normalized_values.append(None)
        else:
            if was_fixed:
                fixed_count += 1
            normalized_values.append(norm)

    df["manual_label"] = normalized_values

    # Penyelarasan urutan baris berdasarkan ID jika tersedia di referensi
    aligned_by_id = False
    if ref_df is not None and id_col is not None:
        ref_id_col = detect_id_column(ref_df)
        if ref_id_col and set(ref_df[ref_id_col].astype(str)).issubset(set(df[id_col].astype(str))):
            lookup = dict(zip(df[id_col].astype(str).str.strip(), df["manual_label"]))
            df = ref_df.copy()
            df["manual_label"] = df[ref_id_col].astype(str).str.strip().map(lookup)
            aligned_by_id = True

    stats = {
        "file": path.name,
        "annotator": annotator_name,
        "rows": len(df),
        "detected_col": label_col,
        "fixed_case_or_alias": fixed_count,
        "invalid_or_empty": invalid_rows,
        "aligned_by_id": aligned_by_id,
        "distribution": df["manual_label"].value_counts(dropna=False).to_dict(),
    }
    return df, stats


def main():
    t0 = time.perf_counter()
    print(f"\n{now_str()}  {BOLD}Validating & Formatting Annotator Files (Stephen & Maxwell){RESET}\n")

    ref_df = read_csv_smart(TEMPLATE_1) if TEMPLATE_1.exists() else None

    step_df, step_stats = validate_and_clean_file(STEP_FILE, "Stephen", ref_df)
    max_df, max_stats = validate_and_clean_file(MAXWELL_FILE, "Maxwell", ref_df)

    has_error = False
    for st in [step_stats, max_stats]:
        print(f"  {CYAN}▶ {st['annotator']} ({st['file']}){RESET}")
        print(f"    • Total Rows          : {st['rows']} (Target: 300)")
        print(f"    • Source Label Column : '{st['detected_col']}' -> standardized to 'manual_label'")
        print(f"    • Auto-Fixed Typos    : {st['fixed_case_or_alias']} rows normalized")
        print(f"    • ID Order Aligned    : {st['aligned_by_id']}")
        print(f"    • Class Distribution  : {st['distribution']}")

        if st["rows"] != 300:
            print(f"    {RED}[FAIL] Jumlah baris bukan 300 ({st['rows']} baris)!{RESET}")
            has_error = True
        if st["invalid_or_empty"]:
            has_error = True
            preview = st["invalid_or_empty"][:10]
            print(f"    {RED}[FAIL] Ditemukan {len(st['invalid_or_empty'])} baris kosong/tidak valid (Baris Excel, Isi): {preview}{RESET}")
        else:
            print(f"    {GREEN}[PASS] Seluruh 300 label valid dan sesuai skema 4 kelas.{RESET}")
        print()

    if has_error:
        print(f"{RED}{BOLD}VALIDASI GAGAL: Perbaiki baris kosong/salah ketik di atas terlebih dahulu sebelum menjalankan Step 04!{RESET}\n")
        sys.exit(1)

    # Simpan versi bersih ke file asli dan ke gold_300_annotator_1/2.csv agar kompatibel 100% dengan Step 04
    step_df.to_csv(STEP_FILE, index=False, encoding="utf-8")
    max_df.to_csv(MAXWELL_FILE, index=False, encoding="utf-8")
    step_df.to_csv(TEMPLATE_1, index=False, encoding="utf-8")
    max_df.to_csv(TEMPLATE_2, index=False, encoding="utf-8")

    # Gabungkan ke spotcheck_adjudication.csv (bersama hasil LLM Llama 3.1 & Qwen 2.5 jika sudah ada)
    if SPOTCHECK_FILE.exists():
        spot_df = read_csv_smart(SPOTCHECK_FILE)
        if len(spot_df) == 300:
            spot_df["stephen_label"] = step_df["manual_label"].values
            spot_df["maxwell_label"] = max_df["manual_label"].values
            spot_df["human_agreement"] = spot_df["stephen_label"] == spot_df["maxwell_label"]

            # Isi final_gold_label otomatis jika Stephen & Maxwell sepakat; jika beda, gunakan majority vote dengan LLM
            final_labels = []
            adjudication_source = []
            has_llama = "llama_label" in spot_df.columns
            has_qwen = "qwen_label" in spot_df.columns

            for _, row in spot_df.iterrows():
                s_lbl = row["stephen_label"]
                m_lbl = row["maxwell_label"]
                if s_lbl == m_lbl:
                    final_labels.append(s_lbl)
                    adjudication_source.append("Human_Unanimous")
                else:
                    votes = [s_lbl, m_lbl]
                    if has_llama and pd.notna(row.get("llama_label")):
                        votes.append(str(row["llama_label"]).strip())
                    if has_qwen and pd.notna(row.get("qwen_label")):
                        votes.append(str(row["qwen_label"]).strip())
                    # Hitung suara terbanyak; jika tetap seri, prioritaskan label valid pertama dari manusia
                    counts = pd.Series(votes).value_counts()
                    if counts.iloc[0] >= 2:
                        final_labels.append(counts.index[0])
                        adjudication_source.append("Human_LLM_Majority")
                    else:
                        final_labels.append(s_lbl)
                        adjudication_source.append("Needs_Manual_Tiebreak")

            spot_df["final_gold_label"] = final_labels
            spot_df["adjudication_source"] = adjudication_source
            spot_df.to_csv(SPOTCHECK_FILE, index=False, encoding="utf-8")

            agree_n = int(spot_df["human_agreement"].sum())
            disagree_n = 300 - agree_n
            tiebreak_n = int((spot_df["adjudication_source"] == "Needs_Manual_Tiebreak").sum())
            print(f"  {CYAN}▶ Sinkronisasi ke {SPOTCHECK_FILE.name}:{RESET}")
            print(f"    • Stephen & Maxwell Sepakat : {GREEN}{agree_n}/300 ({agree_n/3:.2f}%){RESET}")
            print(f"    • Beda Pendapat (Disagree)  : {YELLOW}{disagree_n}/300{RESET} (diselesaikan via Majority Vote LLM)")
            print(f"    • Masih Seri (Tiebreak)     : {YELLOW}{tiebreak_n} baris{RESET} (filter kolom 'adjudication_source == Needs_Manual_Tiebreak' jika ingin cek manual)\n")

    print(f"{GREEN}{BOLD}FORMAT VALIDATION PASSED in {time.perf_counter() - t0:.2f}s! File siap untuk Step 04.{RESET}\n")


if __name__ == "__main__":
    main()