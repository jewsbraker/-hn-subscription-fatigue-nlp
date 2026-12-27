import hashlib
import html
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import joblib
import pandas as pd
import requests
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MANIFEST_FILE = BASE_DIR / "pipeline_manifest.json"
BENCHMARK_CSV = BASE_DIR / "model_benchmark_results.csv"
CM_PLOT = BASE_DIR / "model_confusion_matrices.png"
SNA_PLOT = BASE_DIR / "sna_network_graph.png"
SNA_TOP_ACTORS = BASE_DIR / "sna_top_actors.csv"

VALID_LABELS = ["Dissatisfied", "Satisfied", "Resigned/Lock-in", "Neutral"]

st.set_page_config(
    page_title="HN Subscription Fatigue NLP",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_manifest():
    if MANIFEST_FILE.exists():
        with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_resource
def load_sklearn_models():
    models = {}
    if MODELS_DIR.exists():
        for path in sorted(MODELS_DIR.glob("*.joblib")):
            label = path.stem.replace("plus", "+").replace("_", " ").title()
            models[label] = joblib.load(path)
    return models


@st.cache_resource
def load_transformer():
    tr_dir = MODELS_DIR / "transformer_best"
    hf_repo = os.environ.get("HF_MODEL_REPO", "")
    source = str(tr_dir) if tr_dir.exists() else (hf_repo or None)
    if not source:
        return None, None
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(source)
        model = AutoModelForSequenceClassification.from_pretrained(source)
        model.eval()
        return tokenizer, model
    except Exception:
        return None, None


def hash_username(username: str) -> str:
    salt = os.environ.get("HN_ANON_SALT", "smm_alp_2026_salt")
    return hashlib.sha256(f"{salt}:{username}".encode("utf-8")).hexdigest()[:16]


def clean_html_text(raw: str) -> str:
    text = html.unescape(raw or "")
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_hn_item_id(url: str) -> tuple[str | None, str | None]:
    parsed = urlparse(url.strip())
    if parsed.netloc not in ("news.ycombinator.com", "www.news.ycombinator.com"):
        return None, "URL harus berupa link thread Hacker News (`https://news.ycombinator.com/item?id=...`)."
    if "/user" in parsed.path:
        return None, "Link profil pengguna tidak diizinkan demi privasi. Masukkan link post/thread (`item?id=...`)."
    item_id = parse_qs(parsed.query).get("id", [None])[0]
    if not item_id or not item_id.isdigit():
        return None, "ID thread tidak ditemukan atau tidak valid. Pastikan format URL: `https://news.ycombinator.com/item?id=123456`."
    return item_id, None


def flatten_hn_comments(node: dict, limit: int, out: list[dict]) -> None:
    if len(out) >= limit:
        return
    for child in node.get("children", []):
        if len(out) >= limit:
            break
        txt = clean_html_text(child.get("text", ""))
        author = child.get("author")
        if txt and author:
            out.append({
                "post_id": str(child.get("id", "")),
                "author_id": hash_username(author),
                "timestamp": child.get("created_at", ""),
                "text": txt,
            })
        flatten_hn_comments(child, limit, out)


def predict_sklearn(model, text: str) -> dict:
    classes = list(model.classes_)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([text])[0]
        return {cls: float(p) for cls, p in zip(classes, probs)}
    pred = model.predict([text])[0]
    return {cls: (1.0 if cls == pred else 0.0) for cls in VALID_LABELS}


def predict_transformer(tokenizer, model, text: str) -> dict:
    import torch

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=192)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].numpy()
    id2label = model.config.id2label
    return {id2label[i]: float(probs[i]) for i in range(len(probs))}


def main():
    manifest = load_manifest()
    sklearn_models = load_sklearn_models()
    tokenizer, tr_model = load_transformer()

    st.title("Hacker News Subscription Fatigue & Vendor Lock-In NLP")
    st.caption(
        "4-Class Stance Classification (`Dissatisfied`, `Satisfied`, `Resigned/Lock-in`, `Neutral`) "
        "• Zero-Shot BART + Human-LLM Audit + Social Network Analysis"
    )

    tab_pred, tab_link, tab_bench, tab_sna, tab_annot = st.tabs(
        [
            "Single Post Predictor",
            "Analyze HN Thread Link (Level 2)",
            "Benchmark & Audit",
            "Social Network Analysis (SNA)",
            "Round 2 Annotator (len_label)",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: LIVE STANCE PREDICTOR
    # ------------------------------------------------------------------
    with tab_pred:
        model_options = list(sklearn_models.keys())
        if tr_model is not None:
            model_options.insert(0, "Transformer (distilroberta-base)")

        if not model_options:
            st.error("Folder `models/` belum berisi model. Jalankan `05_train_and_benchmark.py` terlebih dahulu.")
            return

        selected_model = st.selectbox("Pilih Model", model_options)
        sample_text = st.text_area(
            "Masukkan komentar atau opini tentang SaaS / subscription:",
            height=130,
            placeholder="Contoh: We tried migrating off Salesforce last year, but the switching cost and data export lock-in made us stay reluctantly.",
        )

        if st.button("Prediksi Stance", type="primary"):
            if not sample_text.strip():
                st.warning("Isi teks komentar terlebih dahulu.")
            else:
                if selected_model.startswith("Transformer"):
                    scores = predict_transformer(tokenizer, tr_model, sample_text.strip())
                else:
                    scores = predict_sklearn(sklearn_models[selected_model], sample_text.strip())

                ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
                top_label, top_conf = ordered[0]

                col1, col2 = st.columns([1, 2])
                with col1:
                    st.metric("Prediksi Utama", top_label)
                    st.metric("Confidence Score", f"{top_conf * 100:.2f}%")
                with col2:
                    score_df = pd.DataFrame(
                        [{"Stance": k, "Probability": round(v * 100, 2)} for k, v in ordered]
                    )
                    st.bar_chart(score_df.set_index("Stance"))

    # ------------------------------------------------------------------
    # TAB 2: ANALYZE HN THREAD LINK (LEVEL 2)
    # ------------------------------------------------------------------
    with tab_link:
        st.subheader("Analyze Public Hacker News Thread Link")
        st.caption("Masukkan URL thread Hacker News (`news.ycombinator.com/item?id=...`). Username otomatis di-hash (`author_id`) dan jumlah komentar dibatasi.")
        thread_url = st.text_input(
            "Hacker News Thread URL",
            placeholder="https://news.ycombinator.com/item?id=42000000",
        )
        max_comments = st.slider("Maksimal komentar diambil per request", min_value=10, max_value=150, value=50, step=10)
        link_model = st.selectbox("Model Klasifikasi Thread", model_options, key="link_model_select")

        if st.button("Fetch & Analyze Thread", type="primary"):
            item_id, err_msg = extract_hn_item_id(thread_url)
            if err_msg:
                st.error(err_msg)
            else:
                try:
                    resp = requests.get(f"https://hn.algolia.com/api/v1/items/{item_id}", timeout=15)
                    if resp.status_code == 404:
                        st.error("Thread tidak ditemukan atau bersifat privat (404).")
                    elif resp.status_code == 429:
                        st.error("Kuota API tercapai (429 Too Many Requests). Coba lagi beberapa saat.")
                    else:
                        resp.raise_for_status()
                        payload = resp.json()
                        comments: list[dict] = []
                        flatten_hn_comments(payload, max_comments, comments)
                        if not comments:
                            st.warning("Thread ditemukan, tetapi belum memiliki komentar publik untuk diklasifikasikan.")
                        else:
                            st.success(f"Thread: **{payload.get('title', 'HN Discussion')}** — {len(comments)} komentar dianalisis.")
                            rows_out = []
                            for c in comments:
                                if link_model.startswith("Transformer"):
                                    sc = predict_transformer(tokenizer, tr_model, c["text"])
                                else:
                                    sc = predict_sklearn(sklearn_models[link_model], c["text"])
                                top_lbl, top_p = max(sc.items(), key=lambda x: x[1])
                                rows_out.append({
                                    "author_id": c["author_id"],
                                    "timestamp": c["timestamp"],
                                    "predicted_stance": top_lbl,
                                    "confidence_pct": round(top_p * 100, 2),
                                    "text": c["text"],
                                })
                            thread_df = pd.DataFrame(rows_out)
                            col_a, col_b = st.columns(2)
                            with col_a:
                                st.markdown("**Label Mix**")
                                st.bar_chart(thread_df["predicted_stance"].value_counts())
                            with col_b:
                                st.markdown("**Timeline Komentar per Stance**")
                                thread_df["time_bin"] = pd.to_datetime(thread_df["timestamp"], errors="coerce", utc=True).dt.floor("h")
                                tl = thread_df.dropna(subset=["time_bin"]).groupby(["time_bin", "predicted_stance"]).size().unstack(fill_value=0)
                                if not tl.empty:
                                    st.line_chart(tl)
                            st.dataframe(thread_df[["author_id", "timestamp", "predicted_stance", "confidence_pct", "text"]], use_container_width=True, hide_index=True)
                except requests.RequestException as exc:
                    st.error(f"Gagal mengambil data dari HN API: {exc}")

    # ------------------------------------------------------------------
    # TAB 3: BENCHMARK & INTER-ANNOTATOR AUDIT
    # ------------------------------------------------------------------
    with tab_bench:
        st.subheader("Ringkasan Validasi Gold Standard (300 Sampel)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Cohen's Kappa (Human)", f"{manifest.get('cohens_kappa', 0.3461):.4f}")
        c2.metric("Raw Human Agreement", f"{manifest.get('human_percent_agreement_pct', 71.67):.2f}%")
        c3.metric("Balanced Train Rows", f"{manifest.get('balanced_train_rows', 7766):,}")
        c4.metric("Best Macro F1", f"{manifest.get('best_macro_f1_pct', 34.84):.2f}%")

        st.subheader("Perbandingan Model pada Gold-300 Test Set")
        if BENCHMARK_CSV.exists():
            res_df = pd.read_csv(BENCHMARK_CSV)
            st.dataframe(res_df, use_container_width=True, hide_index=True)
        else:
            st.info("File `model_benchmark_results.csv` belum ditemukan.")

        if CM_PLOT.exists():
            st.subheader("Confusion Matrices")
            st.image(str(CM_PLOT), use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: SOCIAL NETWORK ANALYSIS
    # ------------------------------------------------------------------
    with tab_sna:
        st.subheader("Visualisasi Jaringan Diskusi Hacker News")
        if SNA_PLOT.exists():
            st.image(str(SNA_PLOT), use_container_width=True)
        else:
            st.info("File `sna_network_graph.png` belum ditemukan.")

        if SNA_TOP_ACTORS.exists():
            st.subheader("Top Actors (Centrality)")
            actors_df = pd.read_csv(SNA_TOP_ACTORS)
            st.dataframe(actors_df.head(20), use_container_width=True, hide_index=True)

        int_file = BASE_DIR / "sna_integration_findings.json"
        if int_file.exists():
            st.subheader("Tier 2 Community Comparison & Integration Findings (Associations)")
            with open(int_file, "r", encoding="utf-8") as f:
                int_data = json.load(f)
            st.json(int_data)

    # ------------------------------------------------------------------
    # TAB 5: ROUND 2 ANNOTATOR (CHECK & EDIT FROM len_label)
    # ------------------------------------------------------------------
    with tab_annot:
        st.subheader("Round 2 Annotator — Check & Edit (`len_label` Pre-Labeled)")
        pre_file = BASE_DIR / "gold_300_len_prelabeled.csv"
        if not pre_file.exists():
            st.warning("File `gold_300_len_prelabeled.csv` belum tersedia.")
        else:
            annotator_choice = st.radio(
                "Pilih Annotator (File Output):",
                ["Stephen (step_flag_round2.csv)", "Maxwell (maxwell_flag_round2.csv)"],
                horizontal=True,
            )
            out_name = "step_flag_round2.csv" if annotator_choice.startswith("Stephen") else "maxwell_flag_round2.csv"
            out_path = BASE_DIR / out_name

            state_key = f"annot_df_{out_name}"
            if state_key not in st.session_state:
                if out_path.exists():
                    st.session_state[state_key] = pd.read_csv(out_path)
                else:
                    st.session_state[state_key] = pd.read_csv(pre_file)

            adf = st.session_state[state_key]
            filter_mode = st.radio(
                "Filter Baris:",
                ["Hanya yang Berbeda di Ronde 1 (85 baris)", "Semua 300 Baris"],
                horizontal=True,
            )
            if filter_mode.startswith("Hanya"):
                indices = adf.index[adf["round1_stephen"] != adf["round1_maxwell"]].tolist()
            else:
                indices = adf.index.tolist()

            pos_key = f"annot_pos_{out_name}_{filter_mode}"
            if pos_key not in st.session_state:
                st.session_state[pos_key] = 0
            pos = min(st.session_state[pos_key], max(len(indices) - 1, 0))

            if indices:
                row_idx = indices[pos]
                row = adf.loc[row_idx]
                st.caption(f"Menampilkan baris **{pos + 1} dari {len(indices)}** (Index Asli: {row_idx + 1}/300 | `post_id`: `{row['post_id']}`)")
                st.info(f"**Komentar:**\n\n{row['text']}")
                c_m1, c_m2, c_m3 = st.columns(3)
                c_m1.metric("Pre-Label (`len_label`)", str(row.get("len_label", "-")))
                c_m2.metric("Ronde 1 (Step / Max)", f"{row.get('round1_stephen', '-')} / {row.get('round1_maxwell', '-')}")
                c_m3.metric("Label Anda Saat Ini", str(row["manual_label"]))

                b1, b2, b3, b4 = st.columns(4)
                for col_btn, lbl_opt in zip([b1, b2, b3, b4], VALID_LABELS):
                    if col_btn.button(lbl_opt, key=f"btn_{out_name}_{row_idx}_{lbl_opt}", use_container_width=True):
                        adf.at[row_idx, "manual_label"] = lbl_opt
                        adf.to_csv(out_path, index=False, encoding="utf-8")
                        st.session_state[pos_key] = min(pos + 1, len(indices) - 1)
                        st.rerun()

                nav1, nav2, nav3 = st.columns([1, 1, 2])
                if nav1.button("⬅️ Sebelumnya", use_container_width=True) and pos > 0:
                    st.session_state[pos_key] = pos - 1
                    st.rerun()
                if nav2.button("Berikutnya ➡️", use_container_width=True) and pos < len(indices) - 1:
                    st.session_state[pos_key] = pos + 1
                    st.rerun()
                nav3.download_button(
                    f"Download {out_name}",
                    data=adf.to_csv(index=False).encode("utf-8"),
                    file_name=out_name,
                    mime="text/csv",
                    use_container_width=True,
                )

            # Live Round 2 Kappa Preview jika kedua file sudah ada
            s2_path = BASE_DIR / "step_flag_round2.csv"
            m2_path = BASE_DIR / "maxwell_flag_round2.csv"
            if s2_path.exists() and m2_path.exists():
                from sklearn.metrics import cohen_kappa_score
                s2 = pd.read_csv(s2_path)
                m2 = pd.read_csv(m2_path)
                k2 = cohen_kappa_score(s2["manual_label"], m2["manual_label"], labels=VALID_LABELS)
                agr2 = (s2["manual_label"] == m2["manual_label"]).mean() * 100.0
                st.success(f"**Live Round 2 Cohen's Kappa:** `{k2:.4f}` | **Agreement:** `{agr2:.2f}%`")


if __name__ == "__main__":
    main()