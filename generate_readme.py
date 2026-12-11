import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MANIFEST_FILE = BASE_DIR / "pipeline_manifest.json"
README_FILE = BASE_DIR / "README.md"


def load_manifest_metrics() -> dict:
    if MANIFEST_FILE.exists():
        try:
            with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def build_readme(metrics: dict) -> str:
    total_rows = metrics.get("labeled_row_count", 23520)
    kappa = metrics.get("cohens_kappa", "TBD")
    acc = metrics.get("autolabel_accuracy_pct", "TBD")
    err = metrics.get("autolabel_error_rate_pct", "TBD")

    kappa_str = f"{kappa:.4f}" if isinstance(kappa, float) else str(kappa)
    acc_str = f"{acc:.2f}%" if isinstance(acc, float) else str(acc)
    err_str = f"{err:.2f}%" if isinstance(err, float) else str(err)

    lines = [
        "# Hacker News Subscription Fatigue: 4-Class Stance Classification & Social Network Analysis (`hn-subscription-fatigue-nlp`)",
        "",
        "End-to-end Natural Language Processing (NLP) and Social Network Analysis (SNA) pipeline analyzing consumer sentiment, *subscription fatigue*, and *vendor lock-in* across 23,526 Hacker News comments from 98 discussion threads.",
        "",
        "- **Live Interactive Demo (Hugging Face Space):** `[https://huggingface.co/spaces/](https://huggingface.co/spaces/)<username>/hn-subfatigue-classifier`",
        "- **Fine-Tuned Model Weights (Hugging Face Hub):** `[https://huggingface.co/](https://huggingface.co/)<username>/hn-subfatigue-classifier`",
        "",
        "---",
        "",
        "## 1. Research Overview & 4-Class Taxonomy",
        "Unlike standard 3-class sentiment analysis (Positive/Negative/Neutral), this study introduces a domain-specific **4-class stance taxonomy** tailored to SaaS and digital subscription economics:",
        "",
        "| Class Label | Definition & Discourse Indicators |",
        "| :--- | :--- |",
        "| **`Dissatisfied`** | Explicit anger, frustration, betrayal, criticism of price hikes, ads on paid tiers (*enshittification*), or intent to cancel subscriptions. |",
        "| **`Satisfied`** | Positive endorsement, defending subscription value, ad-free user experience, or sustainable software monetization. |",
        "| **`Resigned/Lock-in`** | Dissatisfaction with high recurring costs or vendor lock-in, paired with continued payment due to workplace dependency or lack of viable alternatives. |",
        "| **`Neutral`** | Objective technical explanations, economic observations, or factual questions without emotional stance. |",
        "",
        "---",
        "",
        "## 2. Dataset & Multi-Annotator Validation Protocol",
        f"- **Source:** Algolia Hacker News Search API (98 validated threads; **23,526 clean deduplicated comments**).",
        f"- **Silver Auto-Labeling:** Zero-shot NLI classification using `facebook/bart-large-mnli` across **{total_rows:,} unique comments**.",
        "- **Human-in-the-Loop Gold Standard (300 Stratified Samples):**",
        "  - **Independent Human Annotators:** Manual annotation by team members (`Annotator 1` & `Annotator 2`) to establish inter-rater reliability (**Cohen's kappa >= 0.60**).",
        "  - **Dual-LLM Benchmark & Adjudication:** Pre-annotation using local `llama3.1:8b` and `qwen2.5-coder:7b` via Ollama for *Human-vs-LLM* empirical comparison and tie-breaking during adjudication.",
        f"- **Current Validation Metrics:** Cohen's Kappa = `{kappa_str}` | Silver Auto-Label Accuracy = `{acc_str}` | Auto-Label Error Rate = `{err_str}`",
        "",
        "---",
        "",
        "## 3. Repository Structure",
        "",
        "```text",
        "hn-subscription-fatigue-nlp/",
        "├── 01_scrape_data.py                # HN thread & comment scraper + HTML sanitizer",
        "├── 02_sample_and_autolabel.py       # 300-row gold sampling + GPU zero-shot auto-labeling",
        "├── 03_prefill_and_spotcheck.py      # Dual-LLM (Llama 3.1 & Qwen 2.5) pre-annotation & disagreement export",
        "├── 04_finalize_gold_and_audit.py    # Inter-annotator Cohen's Kappa, error rate audit & class balancing",
        "├── 05_train_and_benchmark.py        # Training & evaluation across 4 model architectures",
        "├── 06_sna_discourse_analysis.py     # Directed reply graph construction, centrality & assortativity",
        "├── app.py                           # Gradio/Streamlit web app for Hugging Face Space deployment",
        "├── generate_readme.py               # Automated README.md generator synced with pipeline_manifest.json",
        "├── pipeline_manifest.json           # Auto-generated metadata, dataset lineage & audit metrics",
        "├── plan.md                          # Project execution roadmap & milestone tracker",
        "└── requirements.txt                 # Python dependencies",
        "```",
        "",
        "---",
        "",
        "## 4. Pipeline Execution Guide",
        "",
        "### Prerequisites",
        "- Python 3.12+ (CUDA-enabled PyTorch recommended for transformer inference/training)",
        "- Local Ollama instance with `llama3.1:8b` and `qwen2.5-coder:7b` (for Step 03)",
        "",
        "```bash",
        "pip install -r requirements.txt",
        "```",
        "",
        "### Step-by-Step Workflow",
        "1. **Data Collection & Cleaning**",
        "   ```bash",
        "   python 01_scrape_data.py",
        "   ```",
        "   *Outputs `hn_subscription_fatigue_clean.csv` (23,526 rows) and initializes `pipeline_manifest.json`.*",
        "",
        "2. **Silver Auto-Labeling & Gold Sample Extraction**",
        "   ```bash",
        "   python 02_sample_and_autolabel.py",
        "   ```",
        "   *Generates `hn_subscription_fatigue_labeled.csv` via `facebook/bart-large-mnli` and exports 300-row annotation templates.*",
        "",
        "3. **Multi-Annotator Reconciliation & Audit**",
        "   ```bash",
        "   python 03_prefill_and_spotcheck.py",
        "   # Complete human labels / spot-check adjudication CSV",
        "   python 04_finalize_gold_and_audit.py",
        "   ```",
        "   *Computes Cohen's kappa, auto-labeling percentage error, and outputs `gold_300_final.csv` + `hn_training_balanced.csv`.*",
        "",
        "4. **Model Benchmarking (4 Architectures)**",
        "   ```bash",
        "   python 05_train_and_benchmark.py",
        "   ```",
        "   *Evaluates TF-IDF + SVM/LogReg, BiLSTM, `roberta-base`, and `microsoft/deberta-v3-base` against the human-adjudicated 300-row Gold Test Set.*",
        "",
        "5. **Social Network Analysis (SNA)**",
        "   ```bash",
        "   python 06_sna_discourse_analysis.py",
        "   ```",
        "   *Computes In-Degree Centrality, Betweenness Centrality, PageRank, and sentiment assortativity across reply networks.*",
        "",
        "---",
        "",
        "## 5. Experimental Results Summary *(Update After Step 05)*",
        "",
        "| Model Architecture | Accuracy | Macro F1 | Weighted F1 | Notes |",
        "| :--- | :---: | :---: | :---: | :--- |",
        "| **TF-IDF + Linear SVM / LogReg** | `TBD` | `TBD` | `TBD` | Classical lexical baseline (`class_weight='balanced'`) |",
        "| **Bidirectional LSTM (BiLSTM)** | `TBD` | `TBD` | `TBD` | Sequential neural baseline |",
        "| **`roberta-base` (Fine-Tuned)** | `TBD` | `TBD` | `TBD` | Pre-trained transformer |",
        "| **`microsoft/deberta-v3-base` (Fine-Tuned)** | `TBD` | `TBD` | `TBD` | Disentangled attention transformer |",
        "",
        "---",
        "",
        "## 6. Authors & Academic Context",
        "Developed for the **Social Media Mining & Business Intelligence (ALP)** final research project at **Universitas Ciputra Surabaya** (Information Systems for Business - Data Science Concentration).",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    manifest_data = load_manifest_metrics()
    content = build_readme(manifest_data)
    with open(README_FILE, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Berhasil membuat {README_FILE.name} di {BASE_DIR}")