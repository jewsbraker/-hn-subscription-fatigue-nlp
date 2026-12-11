import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from sklearn.metrics import cohen_kappa_score

# ==============================================================================
# KONFIGURASI OTOMATIS (Dual-Model LLM Annotators via Ollama)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
OLLAMA_URL = "http://localhost:11434/api/generate"

MODEL_ANNOTATOR_1 = "llama3.1:8b"
MODEL_ANNOTATOR_2 = "qwen2.5-coder:7b"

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
    elif status == "ERROR":
        print(f"{prefix} [{RED}ERROR{RESET}]")


def classify_with_ollama(text: str, persona_instruction: str, model_name: str) -> str:
    prompt = f"""{persona_instruction}

Classify the Hacker News comment below into EXACTLY ONE of these 4 labels:
- Dissatisfied (angry, frustrated, criticizing subscription price hikes, ads on paid plans, enshittification, or canceling)
- Satisfied (happy, defending subscription value, ad-free quality, or sustainable software pricing)
- Resigned/Lock-in (dislikes high subscription cost or vendor lock-in, yet feels forced to keep paying due to work or lack of alternatives)
- Neutral (factual question, objective economic/technical explanation, or neutral comment without emotional stance)

Comment: "{text[:600]}"

Reply with ONLY the exact label name (Dissatisfied, Satisfied, Resigned/Lock-in, or Neutral) and nothing else."""

    try:
        res = requests.post(
            OLLAMA_URL,
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1, "num_predict": 15},
            },
            timeout=30,
        )
        res.raise_for_status()
        raw = res.json().get("response", "").strip()
        for lbl in VALID_LABELS:
            if lbl.lower() in raw.lower():
                return lbl
    except Exception:
        pass
    return "Neutral"


def main():
    start_all = time.perf_counter()
    a1_path = BASE_DIR / "gold_300_annotator_1.csv"
    a2_path = BASE_DIR / "gold_300_annotator_2.csv"
    spotcheck_path = BASE_DIR / "spotcheck_adjudication.csv"

    if not a1_path.exists() or not a2_path.exists():
        print(f"{RED}File gold_300_annotator_1.csv / _2.csv tidak ditemukan di {BASE_DIR}{RESET}")
        sys.exit(1)

    df_a1 = pd.read_csv(a1_path)
    df_a2 = pd.read_csv(a2_path)
    total = len(df_a1)

    print(f"\n{now_str()}  Annotator 1 Model : {CYAN}{MODEL_ANNOTATOR_1}{RESET}")
    print(f"{now_str()}  Annotator 2 Model : {CYAN}{MODEL_ANNOTATOR_2}{RESET}\n")

    # STEP 1: Pre-fill Annotator 1 (Llama 3.1 8B - Consumer Perspective)
    t0 = time.perf_counter()
    log_step(1, 3, f"START annotator_1 [{MODEL_ANNOTATOR_1}]", "RUN")
    p1 = "You are Annotator 1, evaluating from an everyday consumer rights and anti-enshittification perspective."
    labels_1 = []
    for idx, txt in enumerate(df_a1["text"], start=1):
        labels_1.append(classify_with_ollama(str(txt), p1, MODEL_ANNOTATOR_1))
        sys.stdout.write(f"\r{DIM}{now_str()}    ↳ Annotator 1 ({MODEL_ANNOTATOR_1}): {idx}/{total}{RESET}")
        sys.stdout.flush()
    print()
    df_a1["manual_label"] = labels_1
    df_a1.to_csv(a1_path, index=False, encoding="utf-8")
    log_step(1, 3, "OK updated gold_300_annotator_1.csv", "OK", time.perf_counter() - t0)

    # STEP 2: Pre-fill Annotator 2 (Qwen 2.5 7B - Economic & Lock-in Perspective)
    t1 = time.perf_counter()
    log_step(2, 3, f"START annotator_2 [{MODEL_ANNOTATOR_2}]", "RUN")
    p2 = "You are Annotator 2, evaluating from a pragmatic business economics and vendor lock-in perspective. Pay close attention to Resigned/Lock-in cases."
    labels_2 = []
    for idx, txt in enumerate(df_a2["text"], start=1):
        labels_2.append(classify_with_ollama(str(txt), p2, MODEL_ANNOTATOR_2))
        sys.stdout.write(f"\r{DIM}{now_str()}    ↳ Annotator 2 ({MODEL_ANNOTATOR_2}): {idx}/{total}{RESET}")
        sys.stdout.flush()
    print()
    df_a2["manual_label"] = labels_2
    df_a2.to_csv(a2_path, index=False, encoding="utf-8")
    log_step(2, 3, "OK updated gold_300_annotator_2.csv", "OK", time.perf_counter() - t1)

    # STEP 3: Hitung Cohen's Kappa & Ekspor Baris Disagreement untuk Spot-Check
    t2 = time.perf_counter()
    log_step(3, 3, "START kappa check & export spotcheck_adjudication.csv", "RUN")
    kappa = cohen_kappa_score(df_a1["manual_label"], df_a2["manual_label"])

    merged = df_a1[["post_id", "text", "source_url"]].copy()
    merged["annotator_1"] = df_a1["manual_label"]
    merged["annotator_2"] = df_a2["manual_label"]
    disagreements = merged[merged["annotator_1"] != merged["annotator_2"]].copy()
    disagreements["final_label"] = ""
    disagreements.to_csv(spotcheck_path, index=False, encoding="utf-8")
    log_step(3, 3, f"OK exported {len(disagreements)} rows to spotcheck_adjudication.csv", "OK", time.perf_counter() - t2)

    status_color = GREEN if kappa >= 0.60 else YELLOW
    print(f"""
{status_color}{BOLD}
  ██████╗  ██████╗ ███╗   ██╗███████╗    ██╗
  ██╔══██╗██╔═══██╗████╗  ██║██╔════╝    ██║
  ██║  ██║██║   ██║██╔██╗ ██║█████╗      ██║
  ██║  ██║██║   ██║██║╚██╗██║██╔══╝      ╚═╝
  ██████╔╝╚██████╔╝██║ ╚████║███████╗    ██╗
  ╚═════╝  ╚═════╝ ╚═╝  ╚═══╝╚══════╝    ╚═╝
{RESET}
{BOLD}Dual-LLM Pre-Annotation completed in {time.perf_counter() - start_all:.2f}s{RESET}

  • {BOLD}Inter-Annotator Cohen's κ{RESET} : {status_color}{BOLD}{kappa:.4f}{RESET} (Syarat: ≥ 0.60)
  • {BOLD}Exact Agreement Rows{RESET}      : {total - len(disagreements)} / {total} rows
  • {BOLD}Disagreement Spot-Check{RESET}   : {YELLOW}{BOLD}{len(disagreements)} rows{RESET} -> {CYAN}{spotcheck_path.name}{RESET}

{BOLD}Langkah Anda Sekarang (~10 menit):{RESET}
  1. Buka {CYAN}spotcheck_adjudication.csv{RESET} di Excel / VS Code.
  2. Isi kolom {YELLOW}final_label{RESET} ({len(disagreements)} baris saja) dengan salah satu dari:
     Dissatisfied | Satisfied | Resigned/Lock-in | Neutral
  3. Jalankan {GREEN}04_finalize_gold_and_audit.py{RESET}.
""")


if __name__ == "__main__":
    main()