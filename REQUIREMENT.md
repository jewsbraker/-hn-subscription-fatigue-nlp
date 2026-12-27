# REQUIREMENT.md — ALP Social Media Mining (SMM) & Final Project Requirements

Sumber utama: Slide dosen `elearn.uc.ac.id` (Course terkait → Week 16)  
Ukuran kelompok: **3 Mahasiswa** (Lennard Lucius Huang, Stephen, Maxwell)

> **Catatan:** File ini adalah *source of truth* untuk seluruh syarat penilaian. Setiap kali ada slide baru dari Week 16 yang dibaca (via browser agent atau file `.pptx`/`.pdf` lokal), perbarui bagian yang relevan dan beri tanda `[VERIFIED]` atau `[PENDING]`.

---

## 1. Three Model Families (Kelompok 3 Mahasiswa — Minimal 4 Model)

- [x] **Classical (min. 1):** TF-IDF / Bag-of-Words dengan Logistic Regression, Naive Bayes, atau SVM.
  - Status proyek: **3 model sudah selesai** (`Logistic Regression`, `Linear SVM`, `Random Forest`).
- [ ] **Recurrent Network / RNN (min. 1):** LSTM, GRU, atau BiLSTM.
  - Status proyek: **Belum ada** → wajib tambah `BiLSTM` (atau `GRU`).
- [ ] **Transformer — BERT family (min. 2):** Mis. `distilroberta-base`, `distilbert-base-uncased`, `roberta-base` (bahasa Inggris).
  - Status proyek: **Baru 1** (`distilroberta-base`) → wajib tambah 1 model Transformer kedua.

---

## 2. How Every Model Is Evaluated (8 Langkah Wajib)

- [ ] **1. Split first:** Train/validation/test stratified (mis. 70/15/15), duplikat dihapus, **split identik** untuk semua model.
- [ ] **2. Document preprocessing:** Dokumentasikan perbedaan normalisasi antara Classical vs. Transformer.
- [ ] **3. Tune on validation:**
  - Classical: **≥2 hyperparameter** yang di-tune.
  - Neural (RNN & Transformer): **≥5 trials**. Laporkan *search space*, daftar *trials*, dan *best setting*.
- [ ] **4. Second seed:** Re-run **2 konfigurasi terbaik** dengan random seed berbeda; laporkan **rata-rata (mean)**.
- [ ] **5. Test once, at the end:** Metrik utama **Macro-F1**, dilengkapi Accuracy, per-class P/R/F1, dan confusion matrix.
- [ ] **6. Significance test (*Is the winner real?*):** Bootstrap **95% Confidence Interval** atau **McNemar's test**.
- [ ] **7. Error analysis:** Ambil **≥20 misclassified test posts**, kelompokkan berdasarkan penyebab, tampilkan skor pada **≥2 slices** data.
- [ ] **8. Save and reload:** Simpan model, tokenizer, label map, dan ringkasan training; verifikasi prediksi setelah reload **identik**.

---

## 3. Time & Network Analysis (Tier 2 — 3–4 Mahasiswa)

- [x] Directed, weighted graph (`author → author replied to`).
- [ ] Laporkan ukuran graph (*size*), *density*, *components*.
- [ ] Laporkan **≥4 centrality measures** dan siapa akun peringkat tertinggi.
- [ ] **Community detection:** Modularity dengan membandingkan **2 metode atau 2 resolusi**; identifikasi **bridge accounts**.
- [ ] Visualisasi diwarnai berdasarkan **community atau label**.

---

## 4. Integration Is Required (Kelompok 3 Mahasiswa = Minimal 2 Findings)

- [ ] Gabungkan prediksi classifier pada **seluruh komentar yang terkumpul** dengan analisis waktu/jaringan.
- [ ] Laporkan **≥2 temuan** yang tidak terlihat jika analisis dijalankan terpisah (mis. distribusi label per komunitas, konten akun paling sentral, *bridge accounts* pembawa sentimen negatif, atau penyebaran label di rantai balasan).
- [ ] Nyatakan secara eksplisit bahwa prediksi adalah *model output* dan laporkan sebagai **asosiasi, bukan sebab-akibat**.

---

## 5. The Demo Grows Too (Streamlit Community Cloud / Hugging Face Spaces)

- [x] **Fitur 1 — Single post:** Input 1 komentar → prediksi label + confidence score + halaman kedua hasil dataset.
- [ ] **Fitur 2 — Post link (Wajib 3–4 mahasiswa):** Input **link thread publik**, aplikasi fetch komentar, mengklasifikasikannya, menampilkan **label mix** dan **timeline**.
- [ ] **Rules:**
  - Host gratis di **Streamlit Community Cloud** atau **Hugging Face Spaces**.
  - Link hanya mengarah ke post/thread (bukan profil user).
  - Gunakan **Hashed IDs** saja, batasi komentar per request, beri pesan error jelas (post privat / link rusak / kuota habis).
  - URL wajib aktif saat presentasi.

---

## 6. Paper Format (IEEE Conference)

- [ ] **4–6 halaman A4**, Bahasa Inggris (termasuk daftar pustaka), template Word/LaTeX (IEEE) / Overleaf.
- [ ] Struktur:
  1. Title, Abstract (150–250 kata), Keywords
  2. Introduction (stakeholder, keputusan, alasan platform, topik/task, RQ, kontribusi)
  3. Related Work (**≥10 referensi**, **≥6 jurnal/konferensi dari 2021+**, nyata dan dikutip)
  4. Methodology (collection, ethics, labelling & agreement, preprocessing, models, tuning, evaluation, time/network)
  5. Results (model & tuning tables, test results + signifikansi, network results, integrasi)
  6. Discussion (error analysis, makna bagi stakeholder, rekomendasi berprioritas, keterbatasan)
  7. Conclusion
  8. Statements (link data & kode, penggunaan AI, kontribusi penulis)

---

## 7. Tambahan dari Slide Week 16 `[VERIFIED]`

> *Diisi berdasarkan `SMM AFL3-ALP Project Brief` (20 slide) dan `ISB02306504_AFL3_ALP_Brief_SMM.docx.pdf` pada `elearn.uc.ac.id` (Course: `20261_Social Media Mining A`, Week 16).*

### A. Informasi Materi & Mata Kuliah
- **Judul PPT / Materi Week 16:** `AFL 3 & ALP Project Brief` (`SMM AFL3-ALP Project Brief`, 20 slides + PDF `ISB02306504_AFL3_ALP_Brief_SMM.docx.pdf`)
- **Mata Kuliah & Dosen:** `ISB02306504 - Social Media Mining` (Odd Semester 2026/2027) — Satria Adi Nugraha, S.Kom., M.MT., CCPS., CDSS (`satria.nugraha@ciputra.ac.id`)

### B. Deadline & Jadwal Penting
- **Kamis, 10 Des 2026 — Brief & Registrasi:** Daftarkan anggota, platform, topik & keywords, periode koleksi, task klasifikasi & label di Google Sheet *Group Project SMM*. Dua kelompok tidak boleh mendaftarkan platform + topik yang sama.
- **Kamis, 7 Jan 2027 — Mentoring:** Bawa minimal: dataset berlabel beserta skor agreement, model yang sudah dilatih & di-tune pada validation, dan hasil awal analisis waktu/jaringan.
- **Rabu, 13 Jan 2027, 22.00 WIB — Final Submission:** Unggah 1 file ZIP bernama `SMM_G[number].zip` di elearn (`Submission AFL 3 and ALP`). Repo GitHub, demo, dan model di Hugging Face Hub **wajib tetap tidak berubah (*unchanged*)** setelah deadline.
- **Kamis, 14 Jan 2027, 08.20–10.50 WIB — Presentation & Defense:** Presentasi **7–10 menit** per kelompok, dilanjutkan tanya jawab **5–8 menit**.

### C. Rubrik Penilaian & Bobot (Total 44% dari Nilai Akhir)
1. **AFL 3 — 25% dari nilai akhir:**
   - **25% — Select and justify the network representation and analytical methods** *(P2.2)*: Justifikasi node, edge, arah, bobot, filtering, serta pemilihan representasi teks dan model.
   - **25% — Apply, compare and evaluate the network techniques** *(P2.2)*: Penerapan metrik/teknik jaringan sesuai Tier, perbandingan, makna & batasannya, serta tuning & perbandingan model yang adil.
   - **30% — Integrate content and network analysis** *(KU1.2)*: Penggabungan prediksi dengan analisis jaringan/waktu; jumlah temuan sesuai kelompok (≥2 untuk 3 mahasiswa) yang tidak terlihat jika terpisah, dinyatakan sebagai asosiasi.
   - **20% — Interpret and recommend, with limitations** *(KU1.2)*: Rekomendasi berprioritas dan feasible berbasis bukti; keterbatasan data, pelabelan, model, dan jaringan/waktu dijelaskan.
2. **ALP — 19% dari nilai akhir:**
   - **30% — Effectiveness of the integrated design and methods** *(KU5.2)*: Pipeline *reproducible* dari koleksi data sendiri hingga demo ter-deploy sesuai skala kelompok; metode sesuai masalah & data; klasifikasi dan analisis jaringan terintegrasi secara desain.
   - **30% — Evaluation, integration and stakeholder value** *(KU5.2)*: Test set dipakai sekali, uji signifikansi, error analysis dengan penyebabnya, temuan integrasi, rekomendasi berprioritas dan *actionable*.
   - **25% — Scientific paper and visualisations** *(KU5.3)*: Format IEEE dalam batas 4–6 halaman, alur argumen jelas, tabel/gambar memuat bukti, sitasi benar.
   - **15% — Oral communication and individual defense** *(KU5.3)*: Setiap anggota mampu menjelaskan & mempertahankan bagian mana pun (termasuk kode & demo) serta menjawab pertanyaan tentang keterbatasan.

### D. Syarat Tambahan (di luar poin 1–6 di atas)
- **Skala Dataset & Pelabelan (Kelompok 3 Mahasiswa):**
  - Minimal **2,500 komentar** setelah cleaning & deduplikasi *(proyek saat ini: 23,526 — terpenuhi)*.
  - Minimal **300 komentar double-labelled** *(proyek saat ini: 300 baris di `gold_300_final.csv` — terpenuhi)*.
  - **Cohen's Kappa wajib `κ >= 0.60`:** Jika di bawah 0.60, wajib revisi *labelling guideline*, lakukan pelabelan ulang (*relabel*), dan **laporkan kedua ronde** di paper. *(Catatan: proyek saat ini mencatat `κ = 0.3461`, sehingga perlu penanganan/revisi guideline & ronde 2 atau dokumentasi pelaporan dua ronde).*
  - **LLM Pre-labelling:** Diperbolehkan, tetapi **manusia wajib mengecek setiap label pada test set**, dan wajib melaporkan **LLM–human agreement** pada subset double-labelled.
- **Kolom Dataset Wajib & Privasi:**
  - Kolom wajib: `post_id`, `author_id` (salted hash dari username, **jangan raw username**), `timestamp` (dengan time zone), `text`, `parent_id` & `reply_to_author` (wajib 3–4 mahasiswa), `thread_id` / `source_url`, `label` (final label + kedua label anotator pada subset double-labelled).
  - Hapus nomor telepon, email, dan link profil pribadi dari `text`. Tidak boleh ada raw username di paper, repo, atau demo.
- **Repositori GitHub & Model di Hugging Face Hub:**
  - GitHub publik wajib berisi: `README` (masalah, instruksi reproduksi step-by-step, tabel hasil utama, link demo & model), seluruh notebook/script tiap tahap, kode demo, `requirements.txt` dengan versi, serta dataset teranonimkan (jika ToS melarang redistribusi teks, publikasikan ID/hash/reply-link/label di GitHub dan serahkan file penuh ke dosen).
  - Batas ukuran file GitHub adalah **100 MB** (BERT-base ~500 MB) → **wajib upload model terbaik ke Hugging Face Hub** (`huggingface.co`), load dari sana di demo, dan tautkan di `README` & `links.txt`. Model klasik kecil (`.joblib`, `.pkl`) boleh tetap di GitHub.
- **Isi Wajib File ZIP (`SMM_G[number].zip`):**
  1. Paper (`.pdf`) dan sumbernya (`.docx` atau proyek LaTeX).
  2. Slide presentasi (`PPTX` dan `PDF`).
  3. `links.txt` berisi URL GitHub repository, demo, dan model di Hugging Face Hub.
  4. Dataset (anonymised CSV), *data dictionary*, dan *labelling guideline*.
  5. *Contribution statement* (daftar tugas masing-masing anggota).
- **Integritas Akademik:**
  - Dilarang memakai dataset dari Kaggle/HF/GitHub/Zenodo/paper/tugas lama atau teks buatan LLM.
  - Penggunaan AI (ChatGPT, Gemini, Claude, dll.) untuk kode/analisis/bahasa **diperbolehkan** selama dideklarasikan di bagian *Statements* paper dan seluruh angka dapat ditelusuri ke notebook/script.