# ANTIGRAVITY.md — ALP & AFL 3 Social Media Mining Handover

Proyek: **Hacker News Subscription Fatigue & SaaS Vendor Lock-In (NLP + SNA)**  
Mata Kuliah: `ISB02306504 - Social Media Mining` (Odd Semester 2026/2027)  
Total Bobot: **44%** (`AFL 3 = 25%`, `ALP = 19%`)  
Tim (3 Mahasiswa): **Lennard Lucius Huang, Stephen, Maxwell**  
Lingkungan: Windows, VS Code, Python, PyTorch (CUDA — NVIDIA RTX 4050 6GB VRAM)  
Repositori: `jewsbraker/hn-subscription-fatigue-nlp`  
Dokumen Acuan: `3peoplereq.md` (wajib dibaca berdampingan)

> **Aturan Kerja Antigravity:**
> 1. Pertahankan struktur modular per-file (`.py`), bukan satu file `.ipynb` raksasa.
> 2. Setiap perubahan metrik wajib memperbarui `pipeline_manifest.json` dan menjalankan ulang `generate_readme.py`.
> 3. Jangan ada **raw username** di dataset publik, repo, paper, maupun demo—selalu gunakan `author_id` yang sudah di-hash.
> 4. Seluruh file model besar (`*.safetensors`, `models/transformer_best/`) wajib di-ignore di `.gitignore` (batas GitHub 100 MB) dan di-upload ke **Hugging Face Hub**.

---

## 1. Jadwal & Target Kritis

- **Kamis, 7 Jan 2027 — Mentoring:** Dataset berlabel + agreement score, model terlatih & ter-tune di validation, serta hasil awal Tier 2 network analysis.
- **Rabu, 13 Jan 2027, 22.00 WIB — Final Submission:** Unggah 1 file **`SMM_G[number].zip`** di elearn (`Submission AFL 3 and ALP`). Setelah deadline, GitHub repo, demo live, dan model HF Hub **tidak boleh diubah**.
- **Kamis, 14 Jan 2027, 08.20–10.50 WIB — Presentation & Defense:** 7–10 menit presentasi + 5–8 menit tanya jawab individu.

---

## 2. Status Proyek Saat Ini (Sudah Selesai)

- **Dataset:** 23,526 komentar Hacker News terdeduplikasi (`hn_subscription_fatigue_labeled.csv`), 4 kelas *stance*: `Dissatisfied`, `Satisfied`, `Resigned/Lock-in`, `Neutral`.
- **Auto-Labeling & Validasi Ronde 1 (`03b` & `04`):**
  - Zero-shot NLI menggunakan `facebook/bart-large-mnli`.
  - Validasi manual 2 anotator (`step_flag.csv` & `maxwell_flag.csv`) sudah diformat oleh `03b_validate_and_format_annotators.py` dan diaudit oleh `04_finalize_gold_and_audit.py`.
  - **Hasil Ronde 1:** `Cohen's Kappa (κ) = 0.3461`, `Raw Percent Agreement = 71.67%`.
  - Output saat ini: `gold_300_final.csv` (300 baris) dan `hn_training_balanced.csv` (7,766 baris, *leakage-free*).
- **Model Benchmarking (`05b_train_missing_and_eval.py` — Baseline Gold Ronde 1):**
  - `Transformer (distilroberta-base)`: Acc `62.00%`, **Macro-F1 `42.53%`**, Weighted-F1 `63.12%`
  - `Transformer (bert-base-uncased)`: Acc `58.67%`, **Macro-F1 `41.65%`**, Weighted-F1 `60.08%`
  - `TF-IDF + Logistic Regression`: Acc `51.67%`, **Macro-F1 `36.92%`**, Weighted-F1 `53.19%`
  - `RNN (BiLSTM)`: Acc `49.00%`, **Macro-F1 `34.71%`**, Weighted-F1 `50.90%`
  - `TF-IDF + Linear SVM`: Acc `52.33%`, **Macro-F1 `27.44%`**, Weighted-F1 `51.92%`
  - `TF-IDF + Random Forest`: Acc `49.00%`, **Macro-F1 `26.48%`**, Weighted-F1 `48.93%`
  - Lengkap dengan *validation tuning*, *second seed*, uji signifikansi McNemar (`p = 0.1649`) & Bootstrap 95% CI, *error analysis* (`error_analysis_samples.csv` & `error_analysis_slices.csv`), serta verifikasi *save-and-reload* (`exact_match=True`).
- **SNA Tier 2 & Integrasi (`06_sna_discourse_analysis.py`):** 9,632 nodes, 21,872 edges, 5 centrality measures, perbandingan 2 resolusi Louvain (`r=1.0` modularity `0.6115` vs `r=1.5` modularity `0.6094`), *bridge accounts* (`sna_bridge_accounts.csv`), dan 2 temuan integrasi (`sna_integration_findings.json`).
- **Demo Level 1 + Level 2 (`app.py`):** Tab Single Post Predictor + Analyze HN Thread Link (via HN Algolia API, salted hash `author_id`, *label mix*, *timeline*).

---

## 3. Daftar Gap & Perubahan Wajib (Berdasarkan `3peoplereq.md`)

### [PRIORITAS 1 — AKSI AKTIF SEKARANG] Perbaikan Cohen's Kappa (`0.3461` → `>= 0.70`)
- **MASALAH KRITIS:** Ronde 1 menghasilkan `κ = 0.3461` (`85/300` berbeda: 42 kasus `Step:Dissatisfied` vs `Max:Neutral`, 15 kasus `Step:Satisfied` vs `Max:Neutral`), masih di bawah syarat wajib Slide 7 (`κ >= 0.60`).
- **Prosedur Lengkap:** Lihat `labelling_guideline.md` Bagian 3 & 4 (*Decision Tree 4 Langkah* + *SOP Ronde 2*).
  1. Stephen & Maxwell kalibrasi ~15–20 contoh di `gold_300_round2_template.csv` mengikuti `labelling_guideline.md`.
  2. Isi `step_flag_round2.csv` dan `maxwell_flag_round2.csv` secara independen.
  3. Jalankan `04_finalize_gold_and_audit.py` untuk mengaudit **Ronde 1 (`0.3461`) + Ronde 2 (`>= 0.70`)** dan memperbarui `gold_300_final.csv`.
  4. Jika `final_gold_label` berubah, jalankan ulang `05b_train_missing_and_eval.py` dan `06_sna_discourse_analysis.py`.
- **Audit BART & Privasi (Sudah Beres):** Bug `0.00%` di `04_finalize_gold_and_audit.py` sudah diperbaiki (`BART accuracy = 65.67%`, `κ = 0.1995`), PII sudah di-scrub, dan `author_id` sudah *salted hash*.

### [PRIORITAS 2] Model Families & Evaluasi Ketat 8 Langkah (`05b_train_missing_and_eval.py`)
- [x] **Classical (min. 1):** Sudah ada 3 (LogReg, Linear SVM, Random Forest).
- [ ] **RNN (min. 1):** Belum ada → **wajib tambah `BiLSTM` (atau `GRU`)** berbasis PyTorch.
- [ ] **Transformer ke-2 (min. 2):** Baru ada `distilroberta-base` → **wajib tambah `distilbert-base-uncased` atau `roberta-base`**.
- **8 Langkah Evaluasi Wajib yang harus diimplementasikan:**
  1. **Split first:** Stratified train/val/test (mis. 70/15/15), hapus duplikat lintas split, split **identik** untuk semua model.
  2. **Document preprocessing:** Dokumentasikan perbedaan normalisasi Classical vs. Transformer.
  3. **Tune on validation:**
     - Classical: grid/random search **≥ 2 hyperparameter**.
     - Neural (RNN & Transformer): **≥ 5 trials** (lr, epochs, batch size, dll.). Simpan tabel *search space*, daftar *trials*, dan *best setting*.
  4. **Second seed:** Jalankan ulang **2 konfigurasi terbaik** dengan random seed kedua dan laporkan **rata-rata (mean)**.
  5. **Test once, at the end:** Laporkan **Macro-F1** (utama), Accuracy, per-class P/R/F1, confusion matrix, dan penjelasan penanganan *class imbalance*.
  6. **Significance test:** **Bootstrap 95% CI** atau **McNemar's test** (model terbaik vs. *runner-up*).
  7. **Error analysis:** Simpan & kelompokkan **≥ 20 komentar test yang salah prediksi** berdasarkan penyebab (sarkasme, negasi, opini campuran, label noise, panjang teks, dll.) + skor pada **≥ 2 slices** data.
  8. **Save & reload verification:** Simpan model terbaik, tokenizer, label map, dan ringkasan training; buktikan prediksi setelah reload **identik**.

### [PRIORITAS 3] SNA Tier 2 & Integrasi Wajib (`06_sna_discourse_analysis.py`)
- [x] Directed, weighted graph (`hashed author -> author replied to`).
- [ ] Pastikan output & tabel mencakup **size** (nodes & edges), **density**, dan **components**.
- [ ] Hitung **≥ 4 centrality measures** (mis. in-degree, out-degree, PageRank, betweenness, closeness) dan tampilkan akun (hashed) peringkat tertinggi.
- [ ] **Community detection (Modularity):** Bandingkan **2 metode atau 2 resolusi** berbeda (mis. Louvain vs Leiden atau 2 nilai `resolution`), serta identifikasi **bridge accounts**.
- [ ] Pastikan `sna_network_graph.png` diwarnai berdasarkan **community** atau **predicted label**.
- [ ] **Integrasi Konten + Jaringan (Wajib ≥ 2 Temuan):**
  - Jalankan model terbaik pada **seluruh 23,526 komentar**.
  - Gabungkan prediksi dengan jaringan/waktu dan ekstrak **≥ 2 temuan** yang tidak terlihat jika dianalisis terpisah (mis. distribusi label per komunitas, konten akun paling sentral, *bridge accounts* pembawa sentimen negatif, atau penyebaran label di rantai balasan).
  - Tegaskan bahwa hasil adalah **model output** dan bersifat **asosiasi, bukan sebab-akibat**.

### [PRIORITAS 4] Demo Web Level 1 + Level 2 (`app.py`) & Hugging Face Hub
- [x] **Level 1 (Single Post):** Input 1 komentar → prediksi label + confidence score + halaman/tab hasil dataset.
- [ ] **Level 2 (Post Link — WAJIB 3 Mahasiswa):** Tambah tab **Analyze HN Thread Link**:
  - Input URL thread Hacker News publik → fetch komentar publik via **HN Firebase/Algolia API**.
  - Klasifikasikan komentar, tampilkan **label mix** dan **timeline**.
  - **Rules:** Hashed IDs saja, batasi komentar per request, hanya terima link post/thread (bukan profil user), tampilkan pesan error jelas untuk link rusak/privat/kuota habis.
- [ ] **Deployment:** Upload model Transformer terbaik ke **Hugging Face Hub**, lalu deploy `app.py` ke **Streamlit Community Cloud** atau **Hugging Face Spaces** agar URL live saat presentasi.

### [PRIORITAS 5] Packaging Akhir (`SMM_G[number].zip`) & Paper IEEE
- [ ] **GitHub Repo:** Pastikan `.gitignore` mengecualikan `*.safetensors` dan `models/transformer_best/`; update `README.md`, `requirements.txt` (dengan versi paket), dan `main_report.ipynb`.
- [ ] **Paper IEEE Conference (4–6 halaman A4, Bahasa Inggris, template Word/LaTeX/Overleaf):**
  - Abstract (150–250 kata), Introduction, Related Work (**≥ 10 referensi**, **≥ 6 dari tahun 2021+**), Methodology, Results (termasuk tuning, uji signifikansi, Tier 2 SNA, ≥ 2 integrasi), Discussion (≥ 20 error analysis + ≥ 2 slices, stakeholder recs, limitations), Conclusion, dan **Statements** (link data/kode, deklarasi AI, kontribusi penulis).
- [ ] **Isi ZIP Final (`SMM_G[number].zip`):**
  1. Paper (`.pdf` + sumber `.docx`/LaTeX)
  2. Slide presentasi (`PPTX` + `PDF`)
  3. `links.txt` (GitHub repo, Demo live, HF Hub model)
  4. Dataset anonim (`CSV`), `data_dictionary.md`, `labelling_guideline.md`
  5. `contribution_statement.md`

---

## 4. Urutan Eksekusi Tugas untuk Antigravity

1. **Step 04 Fix & Prep Ronde 2:** Perbaiki pembacaan kolom BART auto-label di `04_finalize_gold_and_audit.py` agar akurasi BART tidak `0.00%`, cek anonimasi (`author_id` hashed), dan siapkan file `labelling_guideline.md` + `data_dictionary.md` + template ronde 2 untuk menaikkan `κ >= 0.60`.
2. **Step 05b (`05b_train_missing_and_eval.py`):** Implementasikan **BiLSTM (RNN)** + **Transformer ke-2 (`distilbert-base-uncased` atau `roberta-base`)** beserta seluruh **8 langkah evaluasi wajib** (split seragam, tuning Classical ≥2 param & Neural ≥5 trials, second seed mean, Macro-F1 + CM, Bootstrap 95% CI / McNemar's test, error analysis ≥20 kasus + ≥2 slices, save-and-reload check).
3. **Step 06 Upgrade (`06_sna_discourse_analysis.py`):** Lengkapi metrik Tier 2 (size, density, components, ≥4 centrality measures, perbandingan 2 metode/resolusi modularity, bridge accounts) + **≥ 2 temuan integrasi** dari prediksi model terbaik pada seluruh 23,526 komentar.
4. **Step 07 (`app.py` Upgrade & `requirements.txt`):** Tambahkan fitur