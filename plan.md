# Project Master Plan: Hacker News Subscription Fatigue NLP & SNA (`hn-subscription-fatigue-nlp`)

## 1. Ringkasan Eksekutif & Arsitektur Proyek
* **Topik Penelitian:** Analisis Sentimen & Stance 4 Kelas (*Dissatisfied*, *Satisfied*, *Resigned/Lock-in*, *Neutral*) serta *Social Network Analysis* (SNA) terhadap Fenomena *Subscription Fatigue* dan *Vendor Lock-in* pada Diskusi Komunitas Teknologi (Hacker News).
* **Skala Dataset:** 23.526 komentar bersih dari 98 *thread* diskusi tervalidasi.
* **Arsitektur Validasi (4-Way Multi-Annotator):**
  * **Human Annotator 1 & 2:** Anotasi manual oleh 2 anggota tim pada 300 sampel acak (*Gold Standard*).
  * **LLM Annotator 1 & 2:** Pre-anotasi otomatis menggunakan `llama3.1:8b` dan `qwen2.5-coder:7b` via Ollama lokal sebagai pembanding empiris (*Human vs. LLM Benchmark*) dan *tie-breaker* saat adjudikasi.
* **Target Luaran (Deliverables):**
  1. Repositori GitHub (`hn-subscription-fatigue-nlp`) berisi kode *pipeline* bersih, dokumentasi, dan dataset.
  2. Repositori Model Hugging Face (`hn-subfatigue-classifier`) berisi bobot model terbaik hasil *fine-tuning*.
  3. Aplikasi Demo Interaktif Web pada Hugging Face Space (Streamlit/Gradio) untuk demo AFL 3.
  4. Laporan Akhir / Paper Akademik ALP (mencakup metrik reliabilitas anotasi, *benchmark* 4 model klasifikasi, dan visualisasi jaringan SNA).

---

## 2. Peta Status Pengerjaan Saat Ini

| Fase | Komponen / Deliverable | Output File | Status |
| :--- | :--- | :--- | :--- |
| **Fase 1A** | Data Scraping & Cleaning (98 Thread HN) | `01_scrape_data.py`, `hn_subscription_fatigue_clean.csv` | **[SELESAI]** |
| **Fase 1B** | Auto-Labeling 23.520 Baris (`bart-large-mnli`) | `02_sample_and_autolabel.py`, `hn_subscription_fatigue_labeled.csv` | **[SELESAI]** |
| **Fase 1C** | Dual-LLM Pre-Annotation 300 Sampel | `03_prefill_and_spotcheck.py`, `gold_300_annotator_1.csv`, `_2.csv` | **[SELESAI]** |
| **Fase 1D** | Anotasi Manual 300 Sampel oleh Teman (2 File) | 2 file CSV manual teman | **[SELESAI - Menunggu Penggabungan]** |
| **Fase 2A** | Penggabungan 4 Anotator, Spot-Check & Audit Kappa | `04_merge_4_annotators.py`, `gold_300_final.csv`, `hn_training_balanced.csv` | **[SEDANG BERJALAN / NEXT]** |
| **Fase 2B** | Training & Benchmarking 4 Arsitektur Model NLP | `05_train_and_benchmark.py`, `model_benchmark_results.csv` | **[BELUM]** |
| **Fase 3** | Social Network Analysis (SNA) & Visualisasi Graf | `06_sna_discourse_analysis.py`, grafik jaringan PNG/HTML | **[BELUM]** |
| **Fase 4** | Deployment Model & Aplikasi Demo Web (AFL 3) | `app.py`, `requirements.txt`, Hugging Face Model & Space | **[BELUM]** |
| **Fase 5** | Push Repositori GitHub & Penyusunan Paper ALP | `README.md`, `plan.md`, Dokumen Laporan/Paper | **[BELUM]** |

---

## 3. Detail Langkah Kerja Lengkap (Dari Titik Sekarang Sampai Selesai)

### FASE 1: Akuisisi Data & Multi-Source Annotation **[90% Selesai]**
* **[SELESAI]** **1.1. Scraping & Sanitasi Teks (`01_scrape_data.py`):** Menarik komentar melalui Algolia HN API, menghapus tag HTML, menyaring komentar kosong/duplikat, dan menghasilkan 23.526 baris bersih (`hn_subscription_fatigue_clean.csv`) beserta `pipeline_manifest.json`.
* **[SELESAI]** **1.2. Silver Auto-Labeling & Sampling (`02_sample_and_autolabel.py`):** Melabeli seluruh 23.520 baris memakai Zero-Shot NLI (`facebook/bart-large-mnli`) dengan distribusi awal: *Neutral* (81,6%), *Dissatisfied* (15,1%), *Satisfied* (2,7%), dan *Resigned/Lock-in* (0,6%), serta mengekstrak 300 sampel acak untuk *Gold Standard*.
* **[SELESAI]** **1.3. Dual-LLM Benchmark Annotation (`03_prefill_and_spotcheck.py`):** Menjalankan `llama3.1:8b` dan `qwen2.5-coder:7b` secara lokal pada 300 sampel untuk menghasilkan data pembanding *LLM-to-LLM* dan *Human-vs-LLM*.
* **[ACTION NEEDED - HARI INI]** **1.4. Penggabungan 4 Sumber Anotasi (`04_merge_4_annotators.py`):**
  * **Apa yang harus dilakukan:** Masukkan 2 file CSV hasil anotasi manual teman Anda ke folder `ALP`. Jalankan skrip penggabung 4 sumber untuk menghitung:
    1. **Matriks Cohen's $\kappa$:** Manual 1 vs Manual 2 (syarat utama $\ge 0.60$), Llama 3.1 vs Qwen 2.5, serta rata-rata kesepakatan Manusia vs LLM.
    2. **Adjudikasi & Spot-Check:** Jika Manual 1 dan Manual 2 sepakat, label langsung dikunci. Jika berbeda, gunakan suara LLM sebagai referensi lalu Anda verifikasi final pada baris seri (*tie*) di `spotcheck_adjudication.csv` (~10 menit).
    3. **Audit Error Rate:** Menghitung *Percentage Error* dari `bart-large-mnli` terhadap `gold_300_final.csv`.
    4. **Penyeimbangan Dataset Latih:** Memangkas kelas mayoritas (*Neutral* dari 19.193 menjadi 3.500 baris) agar proporsional dengan *Dissatisfied* dan kelas minoritas, menghasilkan **`hn_training_balanced.csv`** (~7.800 baris).

---

### FASE 2: Pelatihan & Benchmarking 4 Arsitektur Model NLP **[Belum Dikerjakan]**
* **Strategi Eksekusi:**
  * Evaluasi seluruh model wajib diuji pada **300 baris `gold_300_final.csv` (murni label manusia)** sebagai *Test Set* tetap agar komparasi adil dan bebas kebocoran data (*data leakage*).
  * Sisa data di `hn_training_balanced.csv` dibagi 85% *Train* dan 15% *Validation*.
  * Untuk model *Transformer* (`roberta-base` & `deberta-v3-base`), jalankan di **Google Colab T4 GPU gratis** (atau GPU lokal mode FP16) agar suhu laptop tetap aman dan selesai dalam ~8 menit.
* **Detail Langkah (`05_train_and_benchmark.py`):**
  1. **Model 1 — Classical Machine Learning Baseline:** TF-IDF (unigram + bigram, max_features=10.000) + **Linear SVM / Logistic Regression** (`class_weight='balanced'`).
  2. **Model 2 — Deep Learning Sequential Baseline:** **Bidirectional LSTM (BiLSTM)** dengan *embedding layer* + *dropout* + *class weights*.
  3. **Model 3 — Pre-trained Transformer 1:** Fine-tuning **`roberta-base`** (3–4 *epoch*, `lr=2e-5`, *weighted CrossEntropyLoss*).
  4. **Model 4 — Pre-trained Transformer 2:** Fine-tuning **`microsoft/deberta-v3-base`** (3–4 *epoch*, `lr=2e-5`, *weighted CrossEntropyLoss*).
  5. **Output Fase 2:**
     * Tabel perbandingan metrik lengkap: **Accuracy, Macro F1-Score, Weighted F1-Score, Precision, dan Recall** untuk ke-4 model.
     * *Confusion Matrix* untuk model terbaik (mengidentifikasi pola salah tebak, misalnya antara *Dissatisfied* vs *Resigned/Lock-in*).
     * Penyimpanan bobot model terbaik ke folder `saved_best_model/`.

---

### FASE 3: Social Network Analysis (SNA) & Analisis Wacana **[Belum Dikerjakan]**
* **Tujuan:** Menjawab pertanyaan riset kedua—bagaimana struktur interaksi, polarisasi sentimen, dan aktor kunci (*opinion leaders*) terbentuk dalam diskusi *subscription fatigue* di Hacker News.
* **Detail Langkah (`06_sna_discourse_analysis.py` — 100% ringan di CPU):**
  1. **Konstruksi Graf Berarah (*Directed Reply Graph*):** Menggunakan kolom `author_id` dan `reply_to_author` dari `hn_subscription_fatigue_labeled.csv` via pustaka `networkx`.
  2. **Perhitungan Metrik Sentralitas:**
     * *In-Degree Centrality:* Pengguna yang komentarnya paling banyak memicu balasan/perdebatan.
     * *Betweenness Centrality:* Pengguna jembatan yang menghubungkan sub-diskusi berbeda.
     * *PageRank:* Pengaruh relatif aktor dalam keseluruhan jaringan.
  3. **Analisis Assortativity & Echo Chamber:** Mengukur apakah pengguna bersentimen *Dissatisfied* cenderung membalas sesama *Dissatisfied* (ruang gema) atau berdebat langsung dengan kelompok *Satisfied* / *Neutral*.
  4. **Output Fase 3:**
     * Tabel Top-10 Aktor Berpengaruh beserta sentimen dominan mereka.
     * Ekspor visualisasi jaringan beresolusi tinggi (PNG) dan interaktif (HTML/PyVis) untuk dilampirkan di paper ALP.

---

### FASE 4: Deployment Model & Aplikasi Demo Web (AFL 3) **[Belum Dikerjakan]**
* **Detail Langkah:**
  1. **Upload Bobot Model ke Hugging Face Model Hub:**
     * Buat repositori **Model** baru bernama `hn-subfatigue-classifier`.
     * Unggah isi folder `saved_best_model/` (`model.safetensors`, `config.json`, `tokenizer.json`, dll.).
  2. **Bangun Aplikasi Web Interaktif (`app.py`):**
     * Gunakan **Gradio** atau **Streamlit** yang memuat langsung model dari `username/hn-subfatigue-classifier`.
     * **Fitur Wajib Demo AFL 3:**
       * *Tab 1 (Single Comment Analyzer):* Input teks komentar bebas $\rightarrow$ menampilkan prediksi 4 kelas beserta bar probabilitas kepercayaan (*confidence score*).
       * *Tab 2 (Live Hacker News Thread Analyzer):* Input URL atau ID *thread* Hacker News (misal `https://news.ycombinator.com/item?id=...`) $\rightarrow$ menarik komentar secara *real-time* via API, memprediksi sentimen seluruh komentar, dan menampilkan grafik distribusi sentimen *thread* tersebut secara langsung.
       * *Tab 3 (Project Benchmark & SNA Dashboard):* Menampilkan ringkasan tabel perbandingan 4 model dan visualisasi graf SNA proyek.
  3. **Deploy ke Hugging Face Space:**
     * Buat **Space** baru (`hn-subfatigue-classifier`), unggah `app.py` dan `requirements.txt`, lalu verifikasi link publiknya siap didemokan ke dosen.

---

### FASE 5: Dokumentasi Akhir, GitHub & Paper ALP **[Belum Dikerjakan]**
* **Detail Langkah:**
  1. **Rapikan Repositori GitHub (`hn-subscription-fatigue-nlp`):**
     * Unggah semua skrip berurutan (`01_scrape_data.py` hingga `06_sna_discourse_analysis.py`), `app.py`, `plan.md`, `pipeline_manifest.json`, dan dataset CSV bersih/berlabel (jangan unggah file bobot `.safetensors` >100 MB ke GitHub; arahkan ke link Hugging Face).
     * Tulis `README.md` profesional berisi diagram *pipeline*, cara menjalankan kode, dan tautan demo Hugging Face Space.
  2. **Penyusunan Laporan / Paper Akademik ALP:**
     * **Methodology:** Jelaskan proses *scraping* 23.526 baris, skema klasifikasi 4 kelas, dan protokol validasi 4 anotator (2 Human + 2 LLM) beserta nilai **Cohen's $\kappa$** dan **Auto-Label Error Rate**.
     * **Experimental Results:** Sajikan tabel komparasi 4 model (SVM/LogReg vs BiLSTM vs RoBERTa vs DeBERTa-v3) pada *Gold Test Set* 300 baris + analisis *Confusion Matrix*.
     * **Network & Discourse Findings:** Sajikan grafik SNA, pola *echo chamber*, dan temuan kualitatif mengenai fenomena *Resigned/Lock-in* pada layanan berlangganan teknologi.

---

## 4. Checklist Eksekusi Berikutnya (Saat Sudah di Depan Laptop)
- [ ] Masukkan 2 file CSV anotasi manual dari teman ke folder `ALP`.
- [ ] Jalankan skrip **`04_merge_4_annotators.py`** untuk menyatukan ke-4 anotator dan menghitung Cohen's $\kappa$ serta Error Rate.
- [ ] Lakukan *spot-check* final (~10 menit) jika masih ada baris seri 2-vs-2, lalu kunci `gold_300_final.csv` dan `hn_training_balanced.csv`.
- [ ] Jalankan **`05_train_and_benchmark.py`** (disarankan via Google Colab T4 GPU untuk RoBERTa & DeBERTa-v3).
- [ ] Jalankan **`06_sna_discourse_analysis.py`** untuk menghasilkan metrik dan grafik SNA.
- [ ] Unggah model terbaik ke Hugging Face Model Hub dan jalankan `app.py` di Hugging Face Space.
- [ ] Push seluruh kode dan dokumentasi ke repositori GitHub `hn-subscription-fatigue-nlp` dan finalisasi naskah paper ALP.# Project Master Plan: Hacker News Subscription Fatigue NLP & SNA (`hn-subscription-fatigue-nlp`)

## 1. Ringkasan Eksekutif & Arsitektur Proyek
* **Topik Penelitian:** Analisis Sentimen & Stance 4 Kelas (*Dissatisfied*, *Satisfied*, *Resigned/Lock-in*, *Neutral*) serta *Social Network Analysis* (SNA) terhadap Fenomena *Subscription Fatigue* dan *Vendor Lock-in* pada Diskusi Komunitas Teknologi (Hacker News).
* **Skala Dataset:** 23.526 komentar bersih dari 98 *thread* diskusi tervalidasi.
* **Arsitektur Validasi (4-Way Multi-Annotator):**
  * **Human Annotator 1 & 2:** Anotasi manual oleh 2 anggota tim pada 300 sampel acak (*Gold Standard*).
  * **LLM Annotator 1 & 2:** Pre-anotasi otomatis menggunakan `llama3.1:8b` dan `qwen2.5-coder:7b` via Ollama lokal sebagai pembanding empiris (*Human vs. LLM Benchmark*) dan *tie-breaker* saat adjudikasi.
* **Target Luaran (Deliverables):**
  1. Repositori GitHub (`hn-subscription-fatigue-nlp`) berisi kode *pipeline* bersih, dokumentasi, dan dataset.
  2. Repositori Model Hugging Face (`hn-subfatigue-classifier`) berisi bobot model terbaik hasil *fine-tuning*.
  3. Aplikasi Demo Interaktif Web pada Hugging Face Space (Streamlit/Gradio) untuk demo AFL 3.
  4. Laporan Akhir / Paper Akademik ALP (mencakup metrik reliabilitas anotasi, *benchmark* 4 model klasifikasi, dan visualisasi jaringan SNA).

---

## 2. Peta Status Pengerjaan Saat Ini

| Fase | Komponen / Deliverable | Output File | Status |
| :--- | :--- | :--- | :--- |
| **Fase 1A** | Data Scraping & Cleaning (98 Thread HN) | `01_scrape_data.py`, `hn_subscription_fatigue_clean.csv` | **[SELESAI]** |
| **Fase 1B** | Auto-Labeling 23.520 Baris (`bart-large-mnli`) | `02_sample_and_autolabel.py`, `hn_subscription_fatigue_labeled.csv` | **[SELESAI]** |
| **Fase 1C** | Dual-LLM Pre-Annotation 300 Sampel | `03_prefill_and_spotcheck.py`, `gold_300_annotator_1.csv`, `_2.csv` | **[SELESAI]** |
| **Fase 1D** | Anotasi Manual 300 Sampel oleh Teman (2 File) | 2 file CSV manual teman | **[SELESAI - Menunggu Penggabungan]** |
| **Fase 2A** | Penggabungan 4 Anotator, Spot-Check & Audit Kappa | `04_merge_4_annotators.py`, `gold_300_final.csv`, `hn_training_balanced.csv` | **[SEDANG BERJALAN / NEXT]** |
| **Fase 2B** | Training & Benchmarking 4 Arsitektur Model NLP | `05_train_and_benchmark.py`, `model_benchmark_results.csv` | **[BELUM]** |
| **Fase 3** | Social Network Analysis (SNA) & Visualisasi Graf | `06_sna_discourse_analysis.py`, grafik jaringan PNG/HTML | **[BELUM]** |
| **Fase 4** | Deployment Model & Aplikasi Demo Web (AFL 3) | `app.py`, `requirements.txt`, Hugging Face Model & Space | **[BELUM]** |
| **Fase 5** | Push Repositori GitHub & Penyusunan Paper ALP | `README.md`, `plan.md`, Dokumen Laporan/Paper | **[BELUM]** |

---

## 3. Detail Langkah Kerja Lengkap (Dari Titik Sekarang Sampai Selesai)

### FASE 1: Akuisisi Data & Multi-Source Annotation **[90% Selesai]**
* **[SELESAI]** **1.1. Scraping & Sanitasi Teks (`01_scrape_data.py`):** Menarik komentar melalui Algolia HN API, menghapus tag HTML, menyaring komentar kosong/duplikat, dan menghasilkan 23.526 baris bersih (`hn_subscription_fatigue_clean.csv`) beserta `pipeline_manifest.json`.
* **[SELESAI]** **1.2. Silver Auto-Labeling & Sampling (`02_sample_and_autolabel.py`):** Melabeli seluruh 23.520 baris memakai Zero-Shot NLI (`facebook/bart-large-mnli`) dengan distribusi awal: *Neutral* (81,6%), *Dissatisfied* (15,1%), *Satisfied* (2,7%), dan *Resigned/Lock-in* (0,6%), serta mengekstrak 300 sampel acak untuk *Gold Standard*.
* **[SELESAI]** **1.3. Dual-LLM Benchmark Annotation (`03_prefill_and_spotcheck.py`):** Menjalankan `llama3.1:8b` dan `qwen2.5-coder:7b` secara lokal pada 300 sampel untuk menghasilkan data pembanding *LLM-to-LLM* dan *Human-vs-LLM*.
* **[ACTION NEEDED - HARI INI]** **1.4. Penggabungan 4 Sumber Anotasi (`04_merge_4_annotators.py`):**
  * **Apa yang harus dilakukan:** Masukkan 2 file CSV hasil anotasi manual teman Anda ke folder `ALP`. Jalankan skrip penggabung 4 sumber untuk menghitung:
    1. **Matriks Cohen's $\kappa$:** Manual 1 vs Manual 2 (syarat utama $\ge 0.60$), Llama 3.1 vs Qwen 2.5, serta rata-rata kesepakatan Manusia vs LLM.
    2. **Adjudikasi & Spot-Check:** Jika Manual 1 dan Manual 2 sepakat, label langsung dikunci. Jika berbeda, gunakan suara LLM sebagai referensi lalu Anda verifikasi final pada baris seri (*tie*) di `spotcheck_adjudication.csv` (~10 menit).
    3. **Audit Error Rate:** Menghitung *Percentage Error* dari `bart-large-mnli` terhadap `gold_300_final.csv`.
    4. **Penyeimbangan Dataset Latih:** Memangkas kelas mayoritas (*Neutral* dari 19.193 menjadi 3.500 baris) agar proporsional dengan *Dissatisfied* dan kelas minoritas, menghasilkan **`hn_training_balanced.csv`** (~7.800 baris).

---

### FASE 2: Pelatihan & Benchmarking 4 Arsitektur Model NLP **[Belum Dikerjakan]**
* **Strategi Eksekusi:**
  * Evaluasi seluruh model wajib diuji pada **300 baris `gold_300_final.csv` (murni label manusia)** sebagai *Test Set* tetap agar komparasi adil dan bebas kebocoran data (*data leakage*).
  * Sisa data di `hn_training_balanced.csv` dibagi 85% *Train* dan 15% *Validation*.
  * Untuk model *Transformer* (`roberta-base` & `deberta-v3-base`), jalankan di **Google Colab T4 GPU gratis** (atau GPU lokal mode FP16) agar suhu laptop tetap aman dan selesai dalam ~8 menit.
* **Detail Langkah (`05_train_and_benchmark.py`):**
  1. **Model 1 — Classical Machine Learning Baseline:** TF-IDF (unigram + bigram, max_features=10.000) + **Linear SVM / Logistic Regression** (`class_weight='balanced'`).
  2. **Model 2 — Deep Learning Sequential Baseline:** **Bidirectional LSTM (BiLSTM)** dengan *embedding layer* + *dropout* + *class weights*.
  3. **Model 3 — Pre-trained Transformer 1:** Fine-tuning **`roberta-base`** (3–4 *epoch*, `lr=2e-5`, *weighted CrossEntropyLoss*).
  4. **Model 4 — Pre-trained Transformer 2:** Fine-tuning **`microsoft/deberta-v3-base`** (3–4 *epoch*, `lr=2e-5`, *weighted CrossEntropyLoss*).
  5. **Output Fase 2:**
     * Tabel perbandingan metrik lengkap: **Accuracy, Macro F1-Score, Weighted F1-Score, Precision, dan Recall** untuk ke-4 model.
     * *Confusion Matrix* untuk model terbaik (mengidentifikasi pola salah tebak, misalnya antara *Dissatisfied* vs *Resigned/Lock-in*).
     * Penyimpanan bobot model terbaik ke folder `saved_best_model/`.

---

### FASE 3: Social Network Analysis (SNA) & Analisis Wacana **[Belum Dikerjakan]**
* **Tujuan:** Menjawab pertanyaan riset kedua—bagaimana struktur interaksi, polarisasi sentimen, dan aktor kunci (*opinion leaders*) terbentuk dalam diskusi *subscription fatigue* di Hacker News.
* **Detail Langkah (`06_sna_discourse_analysis.py` — 100% ringan di CPU):**
  1. **Konstruksi Graf Berarah (*Directed Reply Graph*):** Menggunakan kolom `author_id` dan `reply_to_author` dari `hn_subscription_fatigue_labeled.csv` via pustaka `networkx`.
  2. **Perhitungan Metrik Sentralitas:**
     * *In-Degree Centrality:* Pengguna yang komentarnya paling banyak memicu balasan/perdebatan.
     * *Betweenness Centrality:* Pengguna jembatan yang menghubungkan sub-diskusi berbeda.
     * *PageRank:* Pengaruh relatif aktor dalam keseluruhan jaringan.
  3. **Analisis Assortativity & Echo Chamber:** Mengukur apakah pengguna bersentimen *Dissatisfied* cenderung membalas sesama *Dissatisfied* (ruang gema) atau berdebat langsung dengan kelompok *Satisfied* / *Neutral*.
  4. **Output Fase 3:**
     * Tabel Top-10 Aktor Berpengaruh beserta sentimen dominan mereka.
     * Ekspor visualisasi jaringan beresolusi tinggi (PNG) dan interaktif (HTML/PyVis) untuk dilampirkan di paper ALP.

---

### FASE 4: Deployment Model & Aplikasi Demo Web (AFL 3) **[Belum Dikerjakan]**
* **Detail Langkah:**
  1. **Upload Bobot Model ke Hugging Face Model Hub:**
     * Buat repositori **Model** baru bernama `hn-subfatigue-classifier`.
     * Unggah isi folder `saved_best_model/` (`model.safetensors`, `config.json`, `tokenizer.json`, dll.).
  2. **Bangun Aplikasi Web Interaktif (`app.py`):**
     * Gunakan **Gradio** atau **Streamlit** yang memuat langsung model dari `username/hn-subfatigue-classifier`.
     * **Fitur Wajib Demo AFL 3:**
       * *Tab 1 (Single Comment Analyzer):* Input teks komentar bebas $\rightarrow$ menampilkan prediksi 4 kelas beserta bar probabilitas kepercayaan (*confidence score*).
       * *Tab 2 (Live Hacker News Thread Analyzer):* Input URL atau ID *thread* Hacker News (misal `https://news.ycombinator.com/item?id=...`) $\rightarrow$ menarik komentar secara *real-time* via API, memprediksi sentimen seluruh komentar, dan menampilkan grafik distribusi sentimen *thread* tersebut secara langsung.
       * *Tab 3 (Project Benchmark & SNA Dashboard):* Menampilkan ringkasan tabel perbandingan 4 model dan visualisasi graf SNA proyek.
  3. **Deploy ke Hugging Face Space:**
     * Buat **Space** baru (`hn-subfatigue-classifier`), unggah `app.py` dan `requirements.txt`, lalu verifikasi link publiknya siap didemokan ke dosen.

---

### FASE 5: Dokumentasi Akhir, GitHub & Paper ALP **[Belum Dikerjakan]**
* **Detail Langkah:**
  1. **Rapikan Repositori GitHub (`hn-subscription-fatigue-nlp`):**
     * Unggah semua skrip berurutan (`01_scrape_data.py` hingga `06_sna_discourse_analysis.py`), `app.py`, `plan.md`, `pipeline_manifest.json`, dan dataset CSV bersih/berlabel (jangan unggah file bobot `.safetensors` >100 MB ke GitHub; arahkan ke link Hugging Face).
     * Tulis `README.md` profesional berisi diagram *pipeline*, cara menjalankan kode, dan tautan demo Hugging Face Space.
  2. **Penyusunan Laporan / Paper Akademik ALP:**
     * **Methodology:** Jelaskan proses *scraping* 23.526 baris, skema klasifikasi 4 kelas, dan protokol validasi 4 anotator (2 Human + 2 LLM) beserta nilai **Cohen's $\kappa$** dan **Auto-Label Error Rate**.
     * **Experimental Results:** Sajikan tabel komparasi 4 model (SVM/LogReg vs BiLSTM vs RoBERTa vs DeBERTa-v3) pada *Gold Test Set* 300 baris + analisis *Confusion Matrix*.
     * **Network & Discourse Findings:** Sajikan grafik SNA, pola *echo chamber*, dan temuan kualitatif mengenai fenomena *Resigned/Lock-in* pada layanan berlangganan teknologi.

---

## 4. Checklist Eksekusi Berikutnya (Saat Sudah di Depan Laptop)
- [ ] Masukkan 2 file CSV anotasi manual dari teman ke folder `ALP`.
- [ ] Jalankan skrip **`04_merge_4_annotators.py`** untuk menyatukan ke-4 anotator dan menghitung Cohen's $\kappa$ serta Error Rate.
- [ ] Lakukan *spot-check* final (~10 menit) jika masih ada baris seri 2-vs-2, lalu kunci `gold_300_final.csv` dan `hn_training_balanced.csv`.
- [ ] Jalankan **`05_train_and_benchmark.py`** (disarankan via Google Colab T4 GPU untuk RoBERTa & DeBERTa-v3).
- [ ] Jalankan **`06_sna_discourse_analysis.py`** untuk menghasilkan metrik dan grafik SNA.
- [ ] Unggah model terbaik ke Hugging Face Model Hub dan jalankan `app.py` di Hugging Face Space.
- [ ] Push seluruh kode dan dokumentasi ke repositori GitHub `hn-subscription-fatigue-nlp` dan finalisasi naskah paper ALP.