import hashlib
import html
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

# ==============================================================================
# KONFIGURASI PROYEK (Sesuai Project Handover Documentation)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_CSV = BASE_DIR / "hn_subscription_fatigue_clean.csv"
MANIFEST_FILE = BASE_DIR / "pipeline_manifest.json"

SECRET_SALT = "smm_group2_subscription_fatigue_2026"
START_TS = 1735689600  # 1 Jan 2025 00:00:00 UTC
END_TS = 1796947199    # 10 Dec 2026 23:59:59 UTC
TARGET_MIN_ROWS = 2500

KEYWORDS = [
    "subscription fatigue",
    "subscription",
    "own nothing",
    "you will own nothing",
    "you will own nothing and will be happy",
    "perpetual license",
    "price increase",
    "ads on paid",
    "cancel subscription",
    "paywall",
    "enshittification",
    "vendor lock-in",
    "subscription model",
    "software subscription",
    "digital ownership",
    "saas fatigue",
]

REQUIRED_TITLE_TERMS = [
    "subscri", "pricing", "price", "tier", "paywall", "ad-supported", "ads",
    "netflix", "spotify", "youtube", "adobe", "icloud", "google one", "kagi",
    "enshittif", "monetiz", "fee", "cost", "cancel", "churn", "free tier",
    "own nothing", "perpetual", "license","ownership", "lock-in", "saas", "cloud", "drm", "ai", "copilot","chatgpt", "claude", "cursor", "steam", "game", "bmw", "car", "hardware"
]

# Warna ANSI untuk terminal (otomatis nonaktif jika terminal tidak mendukung)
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
    prefix = f"{ts}  {step_num} of {total_steps} {message:<58}"
    if status == "RUN":
        print(f"{prefix} [{CYAN}RUN{RESET}]")
    elif status == "OK":
        time_tag = f" in {elapsed:.2f}s" if elapsed is not None else ""
        print(f"{prefix} [{GREEN}OK{RESET}{time_tag}]")
    elif status == "WARN":
        print(f"{prefix} [{YELLOW}WARN{RESET}]")
    elif status == "ERROR":
        print(f"{prefix} [{RED}ERROR{RESET}]")


def print_dbt_banner(total_rows: int, total_threads: int, total_time: float, csv_path: Path):
    passed_target = total_rows >= TARGET_MIN_ROWS
    status_color = GREEN if passed_target else YELLOW
    status_label = "PASS" if passed_target else "WARN (<2500 ROWS)"

    banner = f"""
{status_color}{BOLD}
  ██████╗  ██████╗ ███╗   ██╗███████╗    ██╗
  ██╔══██╗██╔═══██╗████╗  ██║██╔════╝    ██║
  ██║  ██║██║   ██║██╔██╗ ██║█████╗      ██║
  ██║  ██║██║   ██║██║╚██╗██║██╔══╝      ╚═╝
  ██████╔╝╚██████╔╝██║ ╚████║███████╗    ██╗
  ╚═════╝  ╚═════╝ ╚═╝  ╚═══╝╚══════╝    ╚═╝
{RESET}
{BOLD}Completed successfully in {total_time:.2f}s{RESET}

  • {BOLD}Status Target (≥{TARGET_MIN_ROWS:,}){RESET} : {status_color}{BOLD}{status_label}{RESET}
  • {BOLD}Clean Comments Saved{RESET}  : {CYAN}{total_rows:,} rows{RESET}
  • {BOLD}Validated HN Threads{RESET}  : {total_threads:,} threads
  • {BOLD}Output Dataset Path{RESET}   : {csv_path.name}
  • {BOLD}Auto-Discovery File{RESET}   : {MANIFEST_FILE.name}

{status_color}{BOLD}Done. PASS=1 WARN={0 if passed_target else 1} ERROR=0 SKIP=0 TOTAL=1{RESET}
"""
    print(banner)


def hash_author(username: str | None) -> str | None:
    if not username:
        return None
    salted = f"{SECRET_SALT}_{username}".encode("utf-8")
    return hashlib.sha256(salted).hexdigest()[:16]


def clean_text(raw_html: str | None) -> str:
    if not raw_html:
        return ""
    text = html.unescape(raw_html)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\S+@\S+\.\S+", "[EMAIL_REMOVED]", text)
    text = re.sub(r"\+?\d[\d\s\-]{8,}\d", "[PHONE_REMOVED]", text)
    return re.sub(r"\s+", " ", text).strip()


def discover_threads(session: requests.Session) -> dict[str, str]:
    valid_stories: dict[str, str] = {}
    for kw in KEYWORDS:
        url = "https://hn.algolia.com/api/v1/search"
        params = {
            "query": kw,
            "tags": "story",
            "numericFilters": f"created_at_i>={START_TS},created_at_i<={END_TS},num_comments>=80",
            "hitsPerPage": 40,
        }
        try:
            res = session.get(url, params=params, timeout=15)
            res.raise_for_status()
            for hit in res.json().get("hits", []):
                title = hit.get("title", "").lower()
                if any(term in title for term in REQUIRED_TITLE_TERMS):
                    valid_stories[str(hit["objectID"])] = hit.get("title", "")
        except requests.RequestException as exc:
            print(f"{DIM}{now_str()}    ! Warning keyword '{kw}': {exc}{RESET}")
        time.sleep(0.35)
    return valid_stories


def fetch_all_comments(session: requests.Session, valid_stories: dict[str, str]) -> list[dict]:
    all_rows: list[dict] = []
    total_stories = len(valid_stories)

    def extract_comments(node: dict, thread_id: str, parent_author: str | None = None):
        for child in node.get("children", []):
            author = child.get("author")
            text = clean_text(child.get("text"))
            if text and author:
                all_rows.append({
                    "post_id": str(child.get("id")),
                    "author_id": hash_author(author),
                    "timestamp": child.get("created_at"),
                    "text": text,
                    "parent_id": str(child.get("parent_id")),
                    "reply_to_author": hash_author(parent_author),
                    "thread_id": str(thread_id),
                    "source_url": f"https://news.ycombinator.com/item?id={child.get('id')}",
                    "label": "",
                })
            extract_comments(child, thread_id, parent_author=author)

    for idx, sid in enumerate(valid_stories.keys(), start=1):
        try:
            res = session.get(f"https://hn.algolia.com/api/v1/items/{sid}", timeout=15)
            res.raise_for_status()
            data = res.json()
            extract_comments(data, thread_id=sid, parent_author=data.get("author"))
            sys.stdout.write(
                f"\r{DIM}{now_str()}    ↳ Fetching thread {idx}/{total_stories} (ID: {sid}) | Raw collected: {len(all_rows):,}{RESET}"
            )
            sys.stdout.flush()
            time.sleep(0.3)
        except requests.RequestException as exc:
            print(f"\n{DIM}{now_str()}    ! Failed thread {sid}: {exc}{RESET}")
    print()
    return all_rows


def write_manifest(row_count: int, thread_count: int):
    """Menyimpan metadata tabel aktif agar file .py berikutnya & .ipynb otomatis mendeteksi."""
    manifest = {
        "project": "Subscription Fatigue & Consumer Trust Across Price-Sensitivity Segments",
        "platform": "Hacker News (Algolia API)",
        "active_dataset": OUTPUT_CSV.name,
        "row_count": row_count,
        "thread_count": thread_count,
        "target_labels": ["Dissatisfied", "Satisfied", "Resigned/Lock-in", "Neutral"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def main():
    pipeline_start = time.perf_counter()
    print(f"\n{now_str()}  Running with python {sys.version.split()[0]} | Target dir: {BASE_DIR}")
    print(f"{now_str()}  Found 1 source pipeline: hacker_news_subscription_fatigue\n")

    session = requests.Session()
    session.headers.update({"User-Agent": "SMM-Academic-Research-Scraper/1.0"})

    # STEP 1: Discover Threads
    t0 = time.perf_counter()
    log_step(1, 3, "START source hn.algolia_search [discover_threads]", "RUN")
    valid_stories = discover_threads(session)
    log_step(1, 3, f"OK discovered {len(valid_stories)} validated threads", "OK", time.perf_counter() - t0)

    if not valid_stories:
        log_step(1, 3, "No threads matched criteria. Check network or keywords.", "ERROR")
        sys.exit(1)

    # STEP 2: Extract Comment Trees
    t1 = time.perf_counter()
    log_step(2, 3, "START model raw.hn_comments [extract_comment_trees]", "RUN")
    all_rows = fetch_all_comments(session, valid_stories)
    log_step(2, 3, f"OK extracted {len(all_rows):,} raw comments", "OK", time.perf_counter() - t1)

    # STEP 3: Deduplicate, Sanitize & Export
    t2 = time.perf_counter()
    log_step(3, 3, "START table clean.hn_subscription_fatigue [dedup_filter]", "RUN")
    df = pd.DataFrame(all_rows).drop_duplicates(subset=["post_id"])
    df = df[df["text"].str.len() >= 25].reset_index(drop=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    write_manifest(row_count=len(df), thread_count=len(valid_stories))
    log_step(3, 3, f"OK materialized {OUTPUT_CSV.name} ({len(df):,} rows)", "OK", time.perf_counter() - t2)

    total_elapsed = time.perf_counter() - pipeline_start
    print_dbt_banner(len(df), len(valid_stories), total_elapsed, OUTPUT_CSV)


if __name__ == "__main__":
    main()