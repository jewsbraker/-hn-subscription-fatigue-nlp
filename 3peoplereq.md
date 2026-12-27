# 3peoplereq.md — Panduan Lengkap Tugas Kelompok 3 Mahasiswa (AFL 3 & ALP Social Media Mining)

Disusun berdasarkan **SMM AFL3-ALP Project Brief (20 Slide)** & **ISB02306504_AFL3_ALP_Brief_SMM.docx.pdf** (Week 16 — `elearn.uc.ac.id`).  
Mata Kuliah: `ISB02306504 - Social Media Mining` (Odd Semester 2026/2027)  
Dosen: Satria Adi Nugraha, S.Kom., M.MT., CCPS., CDSS (`satria.nugraha@ciputra.ac.id`)  
Total Bobot Nilai: **44% dari nilai akhir** (**AFL 3 = 25%**, **ALP = 19%**).

---

## 1. Ringkasan Syarat Khusus Kelompok 3 Mahasiswa

| Komponen | Syarat Wajib Kelompok 3 Mahasiswa |
|---|---|
| **Platform & Data** | Platform dengan struktur balasan antar-user (*who replies to whom*, mis. Hacker News, YouTube, Reddit, Threads, X, komentar berita). Tidak boleh pakai dataset jadi (Kaggle/HF/GitHub/Zenodo/paper/tugas lama) atau teks buatan LLM. |
| **Jumlah Komentar** | Minimal **2,500 komentar** bersih setelah cleaning & deduplikasi. |
| **Double-Labelling & Agreement** | Minimal **300 komentar** dilabeli independen oleh 2 orang. **Cohen's Kappa wajib `κ >= 0.60`** (jika `< 0.60`, wajib revisi *labelling guideline*, relabel, dan laporkan kedua ronde). Jika memakai LLM pre-labelling, **manusia wajib mengecek seluruh label test set** dan melaporkan **LLM–human agreement** pada subset double-labelled. |
| **Jumlah Model** | Minimal **4 model** dari **3 keluarga**: **≥ 1 Classical** (TF-IDF/BoW + LogReg/NB/SVM), **≥ 1 RNN** (LSTM/GRU/BiLSTM), dan **≥ 2 Transformer berbeda** (keluarga BERT). |
| **Time & Network Analysis** | **Tier 2 (Reply Network)**: Directed, weighted graph (`author -> author replied to`), size, density, components, **≥ 4 centrality measures**, community detection (modularity dengan **2 metode atau 2 resolusi dibandingkan**), **bridge accounts**, dan visualisasi network berdasar community/label. *(Perubahan network seiring waktu hanya wajib untuk 4 mahasiswa, opsional untuk 3 mahasiswa).* |
| **Integrasi** | Minimal **2 temuan integrasi** (menggabungkan prediksi classifier pada **seluruh komentar** + analisis jaringan/waktu) yang tidak terlihat jika analisis dijalankan terpisah. Wajib dinyatakan sebagai **asosiasi, bukan sebab-akibat**. |
| **Demo Web** | **Level 1 (Single Post) + Level 2 (Post Link)**: Host gratis di Streamlit Community Cloud / Hugging Face Spaces. Bisa input 1 teks (prediksi + confidence + ringkasan dataset) **dan** input link post/thread publik untuk fetch komentar via API, klasifikasi, lalu tampilkan **label mix** dan **timeline**. *(Level 3 network view di demo hanya wajib untuk 4 mahasiswa).* |
| **Paper** | **IEEE Conference format**, **4–6 halaman A4**, Bahasa Inggris (termasuk daftar pustaka). Minimal **10 referensi**, dengan **≥ 6 paper jurnal/konferensi tahun 2021+**. |
| **Presentasi & Defense** | **7–10 menit** presentasi + **5–8 menit** tanya jawab. **Setiap anggota** wajib bisa menjelaskan dan mempertahankan bagian mana pun, termasuk kode dan demo. |

---

## 2. Checklist Lengkap Keseluruhan Tugas

### A. Registrasi & Pengumpulan Data
- [ ] **Registrasi** di Google Sheet *Group Project SMM* (anggota, platform, topik & keywords, periode koleksi, task klasifikasi & label). Dua kelompok tidak boleh memakai platform + topik yang sama.
- [ ] Koleksi data sendiri via API resmi / scraper / manual dari postingan publik (**≥ 2,500 komentar** setelah cleaning & deduplikasi).
- [ ] **Kolom Dataset Wajib:**
  - `post_id` (ID asli platform)
  - `author_id` (**salted hash** dari username, jangan raw username)
  - `timestamp` (tanggal & waktu lengkap dengan time zone)
  - `text` (teks asli, bersihkan nomor telepon, email, dan link profil pribadi)
  - `parent_id` & `reply_to_author` (wajib untuk 3–4 mahasiswa; kosong untuk top-level post)
  - `thread_id` atau `source_url`
  - `label` (label final + kedua label anotator pada subset 300 baris double-labelled)

### B. Labelling Guideline, Agreement, & Etika
- [ ] Buat **Labelling Guideline** tertulis terlebih dahulu: definisi kelas, 2–3 contoh per kelas, dan aturan kasus sulit (sarkasme, opini campuran, pertanyaan, off-topic).
- [ ] Lakukan **double-labelling** independen pada **≥ 300 komentar**.
- [ ] Hitung **Cohen's Kappa (`κ >= 0.60`)**. Jika di bawah `0.60`, revisi guideline, lakukan ronde 2 pelabelan ulang, catat cara resolusi konflik (*gold label set*), dan laporkan **kedua ronde** di paper.
- [ ] Jika menggunakan LLM pre-labelling: manusia wajib memverifikasi **setiap label di test set**, dan laporkan **LLM–human agreement** pada subset double-labelled.
- [ ] Pastikan tidak ada raw username di dataset publik, paper, repo, maupun demo.

### C. Pemodelan & Evaluasi Ketat (8 Langkah Wajib)
Minimal **4 model**: `≥ 1 Classical` + `≥ 1 RNN (LSTM/GRU/BiLSTM)` + `≥ 2 Transformer berbeda`.
1. [ ] **Split first:** Stratified train/val/test (mis. 70/15/15) sebelum fitting apa pun; hapus duplikat lintas split; gunakan split yang **identik** untuk semua model.
2. [ ] **Document preprocessing:** Jelaskan pilihan preprocessing (Classical biasanya butuh normalisasi lebih banyak dibanding Transformer).
3. [ ] **Tune on validation:**
   - Classical: grid/random search pada **≥ 2 hyperparameter**.
   - Neural (RNN & Transformer): **≥ 5 trials** (lr, epochs, batch size, dll.).
   - Laporkan *search space*, jumlah/daftar *trials*, dan *best setting*.
4. [ ] **Second seed:** Jalankan ulang **2 konfigurasi terbaik** dengan random seed kedua dan laporkan **rata-rata (mean)**.
5. [ ] **Test once, at the end:** Metrik utama **Macro-F1**, dilengkapi Accuracy, per-class Precision/Recall/F1, confusion matrix, dan penjelasan penanganan *class imbalance*.
6. [ ] **Significance test (*Is the winner real?*):** **Bootstrap 95% Confidence Interval** atau **McNemar's test** membandingkan model terbaik vs *runner-up*.
7. [ ] **Error analysis:** Baca **≥ 20 komentar test yang salah prediksi**, kelompokkan berdasarkan penyebab (sarkasme, slang, negasi, opini campuran, label noise, panjang teks, dll.), dan laporkan performa pada **≥ 2 slices** data.
8. [ ] **Save and reload:** Simpan model terbaik, tokenizer, label map, dan ringkasan training; reload dan buktikan prediksi **identik**.

### D. Time & Network Analysis (Tier 2 — Wajib 3–4 Mahasiswa)
- [ ] Bangun **directed, weighted graph** (`hashed author -> author replied to`, bobot = jumlah balasan).
- [ ] Laporkan **size** (nodes & edges), **density**, dan **components**.
- [ ] Hitung dan bandingkan **≥ 4 centrality measures** (mis. in-degree, out-degree, PageRank, betweenness, closeness, atau eigenvector) dan sebutkan akun (hashed) peringkat tertinggi.
- [ ] Lakukan **community detection** dengan modularity, **bandingkan 2 metode atau 2 resolusi berbeda** (mis. Louvain vs Leiden atau dua nilai `resolution`), serta identifikasi **bridge accounts** antar-komunitas.
- [ ] Buat **visualisasi network** yang diwarnai berdasarkan **community** atau **predicted label**.

### E. Integrasi Konten & Jaringan (Wajib Minimal 2 Temuan)
- [ ] Jalankan classifier terbaik pada **seluruh komentar yang terkumpul**.
- [ ] Gabungkan hasil prediksi dengan analisis jaringan/waktu dan laporkan **≥ 2 temuan** yang tidak terlihat jika masing-masing analisis berdiri sendiri (contoh: distribusi label per komunitas, apa yang diposting akun paling sentral, apakah *bridge accounts* membawa sentimen/stance tertentu, atau penyebaran label di rantai balasan).
- [ ] Tegaskan secara eksplisit bahwa prediksi adalah **model output** dan laporkan seluruh temuan sebagai **asosiasi, bukan sebab-akibat**.

### F. Demo Web, GitHub Repository, & Hugging Face Hub
- [ ] **Upload model terbaik** (Transformer, ~500 MB) ke **Hugging Face Hub** (`huggingface.co`) karena batas ukuran file GitHub adalah **100 MB**. Model klasik kecil (`.joblib`/`.pkl`) boleh di GitHub.
- [ ] **Bangun & deploy Demo Web** (gratis di **Streamlit Community Cloud** atau **Hugging Face Spaces**, load model dari HF Hub):
  - **Level 1 (Single post):** Tempel 1 komentar → prediksi label & confidence score + halaman/tab hasil dataset (distribusi label per waktu atau per komunitas).
  - **Level 2 (Post link):** Tempel link post/video/thread publik → ambil komentar publik via API platform, klasifikasikan, tampilkan **label mix** dan **timeline**.
  - **Aturan Demo:** Link hanya boleh mengarah ke post/thread (bukan profil user), tampilkan hashed IDs saja, batasi jumlah komentar per request, berikan pesan error yang jelas (post privat / link rusak / kuota habis), dan pastikan URL aktif saat presentasi.
- [ ] **Rapikan GitHub Repository Publik:**
  - `README.md`: deskripsi masalah, instruksi reproduksi *step-by-step*, tabel hasil utama, link ke demo dan model HF Hub.
  - Seluruh notebook/script (collection, labelling stats, preprocessing, training, tuning, evaluation, time/network analysis), kode demo, `requirements.txt` dengan versi paket, dan dataset teranonimkan.

### G. Paper IEEE Conference (4–6 Halaman A4, Bahasa Inggris)
- [ ] Gunakan template IEEE Conference (Word / LaTeX / Overleaf) dan hapus seluruh teks panduan template.
- [ ] Pastikan panjang **4–6 halaman** termasuk daftar pustaka.
- [ ] **Struktur Wajib:**
  1. **Title, Abstract (150–250 kata), Keywords**
  2. **Introduction:** Stakeholder, masalah & keputusan yang didukung; alasan memilih platform, topik & task; research questions; kontribusi.
  3. **Related Work:** **≥ 10 referensi**, minimal **6 paper jurnal/konferensi dari tahun 2021 ke atas**; seluruh referensi nyata dan dikutip di teks.
  4. **Methodology:** Metode koleksi (platform, metode, keywords, periode, jumlah), etika & privasi, labelling & agreement, preprocessing, model, tuning, evaluasi, serta analisis waktu/jaringan.
  5. **Results:** Tabel model & tuning, hasil test + uji signifikansi, hasil analisis jaringan, dan **≥ 2 temuan integrasi**.
  6. **Discussion:** Error analysis (≥ 20 error + ≥ 2 slices), makna temuan bagi stakeholder, rekomendasi berprioritas & *actionable*, serta keterbatasan (data, labelling, model, network).
  7. **Conclusion**
  8. **Statements** *(setelah Conclusion)*: link data & kode, deklarasi penggunaan AI (alat & tujuan), dan kontribusi masing-masing penulis.

---

## 3. Jadwal, Rubrik Penilaian, & Isi Submission ZIP

### Jadwal Penting
- **Kamis, 7 Jan 2027 — Mentoring:** Bawa minimal dataset berlabel + agreement score, model yang sudah dilatih & di-tune pada validation, dan hasil awal analisis waktu/jaringan.
- **Rabu, 13 Jan 2027, 22.00 WIB — Final Submission:** Unggah 1 file **`SMM_G[number].zip`** di elearn (`Submission AFL 3 and ALP`). GitHub repo, demo, dan model di HF Hub harus tetap **tidak berubah (*unchanged*)** setelah deadline.
- **Kamis, 14 Jan 2027, 08.20–10.50 WIB — Presentation & Defense:** 7–10 menit presentasi + 5–8 menit tanya jawab.

### Isi Wajib `SMM_G[number].zip`
1. **Paper** (`.pdf`) dan file sumbernya (`.docx` atau proyek LaTeX).
2. **Slide presentasi** (`PPTX` dan `PDF`).
3. **`links.txt`** berisi URL GitHub repository, URL demo live, dan URL model di Hugging Face Hub.
4. **Dataset** (anonymised CSV), **data dictionary**, dan **labelling guideline**.
5. **Contribution statement** (rincian tugas masing-masing anggota).

### Ringkasan Rubrik Penilaian (Target Nilai A)
- **AFL 3 (25% nilai akhir):**
  1. `25%` — Justifikasi representasi jaringan (nodes, edges, arah, bobot, filtering) dan pemilihan representasi teks & model.
  2. `25%` — Penerapan, perbandingan, dan evaluasi teknik jaringan (sesuai Tier 2) serta tuning & perbandingan model yang adil.
  3. `30%` — Integrasi analisis konten & jaringan (≥ 2 temuan gabungan yang dinyatakan sebagai asosiasi).
  4. `20%` — Interpretasi, rekomendasi berprioritas berbasis bukti, dan keterbatasan (data, labelling, model, network).
- **ALP (19% nilai akhir):**
  1. `30%` — Efektivitas desain & metode terintegrasi (pipeline *reproducible* dari data sendiri sampai demo ter-deploy).
  2. `30%` — Evaluasi (test once, uji signifikansi, error analysis), integrasi, dan nilai bagi stakeholder.
  3. `25%` — Kualitas paper IEEE (4–6 halaman, argumen runtut, tabel/gambar jelas, sitasi tepat).
  4. `15%` — Komunikasi lisan & defense individu (semua anggota menguasai seluruh bagian termasuk kode & demo).

---

## 4. Rekomendasi Pembagian Kerja untuk 3 Orang (Tetap Kuasai Semua Bagian saat Defense)

1. **Anggota 1 — Data, Labelling & NLP Modeling Lead:**
   - Koleksi & anonimasi dataset, penulisan *labelling guideline* + *data dictionary*, audit Cohen's Kappa (`κ >= 0.60`) & LLM–human agreement.
   - Training & tuning 4+ model (Classical, RNN, 2 Transformers), second seed, significance test, error analysis, serta upload model terbaik ke Hugging Face Hub.
2. **Anggota 2 — Social Network Analysis (SNA), Integrasi & Demo Lead:**
   - Analisis jaringan Tier 2 (size, density, components, ≥ 4 centrality measures, perbandingan 2 metode/resolusi modularity, bridge accounts, visualisasi).
   - Menggabungkan prediksi model seluruh dataset dengan jaringan untuk menghasilkan ≥ 2 temuan integrasi.
   - Membangun & men-deploy Demo Web Level 1 + Level 2 (Single post + Post link) ke Streamlit Cloud / HF Spaces serta merapikan `README.md` & `links.txt`.
3. **Anggota 3 — IEEE Paper, Referensi, Slide & Project Packaging Lead:**
   - Menyusun paper IEEE 4–6 halaman (termasuk mencari & menyitir ≥ 10 referensi dengan ≥ 6 dari 2021+, merangkum tabel hasil, menyusun rekomendasi stakeholder & keterbatasan, serta bagian *Statements*).
   - Membuat slide presentasi (`PPTX` + `PDF`), *contribution statement*, dan memverifikasi kelengkapan paket `SMM_G[number].zip`.

> **Catatan Penting Defense:** Meskipun pengerjaan dibagi 3, saat sesi tanya jawab (**5–8 menit**), dosen dapat menanyakan kode, metode, atau demo kepada **siapa saja**. Pastikan seluruh anggota melakukan *code & result walkthrough* bersama sebelum 14 Jan 2027.
