# *"You Will Own Nothing and Be Happy"?*
## Quantifying Subscription Fatigue and Consumer Trust Erosion Across Price-Sensitivity Segments

---

## 1. Executive Summary & Project Handover Overview

Dokumen ini merupakan panduan lengkap (*handover documentation*) untuk proyek **Social Media Mining (SMM)** yang dirancang untuk memenuhi dua luaran utama secara terintegrasi:
1. **AFL 3 (Technical Project & Interactive Demo):** Aplikasi *pipeline* pemrosesan bahasa alami (*Natural Language Processing*) end-to-end dengan komparasi 4 arsitektur model (*Classical ML, Deep Learning RNN, dan 2 Transformer*) beserta demo prediksi interaktif (*single text* & *post/thread link*).
2. **ALP (Academic Conference Paper):** Artikel ilmiah multidisiplin (Sistem Informasi Bisnis, Ekonomi Digital, Pemasaran, dan Ilmu Komputer) yang mengkaji pergeseran model bisnis dari kepemilikan (*perpetual ownership*) menuju ekonomi sewa (*subscription access*) serta dampaknya terhadap kepercayaan konsumen di berbagai lapisan daya beli.

### Ringkasan Identitas Proyek (Spreadsheet Kelas)
* **Platform / Social Media:** Hacker News (via Algolia HN Search & Items API)
* **Topics:** `Subscription Fatigue & Consumer Trust Across Price-Sensitivity Segments`
* **Target Labels (4-Class Sentiment/Stance):** `Dissatisfied`, `Satisfied`, `Resigned/Lock-in`, `Neutral`
* **Time Window:** `1 Jan 2025 - 10 Dec 2026`
* **Target Volume Dataset:** $\ge 2,500$ komentar bersih berbahasa Inggris (*clean English comments*)
* **Target Sampel Anotasi Manual:** $300$ komentar (dilabeli secara independen oleh 2 anotator dengan syarat reliabilitas **Cohen's $\kappa \ge 0.60$**)

---

## 2. Latar Belakang Konseptual & Kerangka Teori (*Theoretical Framing*)

### 2.1 Fenomena *"You Will Own Nothing and Be Happy"* & *Enshittification*
Dalam satu dekade terakhir, ekosistem digital mengalami pergeseran struktural dari model **kepemilikan permanen (*perpetual license / ownership*)**—seperti pembelian perangkat lunak sekali bayar, media fisik, dan penyimpanan lokal—menuju model **akses berlangganan (*subscription-based access*)**. Slogan populer *"You will own nothing and be happy"* awalnya menggambarkan efisiensi ekonomi berbagi (*sharing economy*), namun dalam praktiknya sering memicu fenomena ***Enshittification***:
1. **Kenaikan Harga Berulang (*Recurring Price Hikes*):** Layanan menaikkan tarif bulanan setelah pengguna terikat pada ekosistem.
2. **Penyisipan Iklan pada Paket Berbayar (*Ad-Supported Tiers*):** Konsumen tetap dipaksa menonton iklan meskipun sudah membayar biaya langganan.
3. **Pemangkasan Fitur (*Tier-Gating / Digital Shrinkflation*):** Fitur dasar yang sebelumnya gratis dipindahkan ke paket premium yang lebih mahal.
4. **Ancaman Kehilangan Akses (*Zero Ownership Risk*):** Begitu pembayaran dihentikan atau akun diblokir secara otomatis, konsumen kehilangan akses penuh terhadap file, foto, karya, maupun alat kerjanya.

### 2.2 Stratifikasi Daya Beli Konsumen (*Price-Sensitivity Segments*)
Dampak *subscription fatigue* tidak dirasakan secara seragam oleh seluruh lapisan masyarakat. Dalam penelitian ini, narasi konsumen dianalisis melintasi empat lapisan sensitivitas harga yang diekstraksi dari indikator tekstual (*text-based price-sensitivity cues*):

| Segmen Konsumen | Deskripsi Karakteristik | Indikator Narasi di Teks (*Cues*) | Pola Reaksi Dominan |
| :--- | :--- | :--- | :--- |
| **1. Budget-Conscious / Price-Sensitive**<br>*(Kalangan Hemat / Daya Beli Terbatas)* | Mahasiswa, *freelancer*, atau pengguna di pasar berkembang (*emerging markets*) yang sangat sensitif terhadap kenaikan biaya bulanan sekecil apa pun. | *"can't afford", "too expensive", "free tier", "student discount", "piracy", "cancel", "purchasing power"* | Cepat mengalami *churn* (berhenti berlangganan) dan bersikap **`Dissatisfied`**. |
| **2. Value-Seeking Middle Tier**<br>*(Kalangan Menengah)* | Konsumen umum yang bersedia membayar tarif wajar, namun merasa dicurangi ketika layanan berbayar tetap menyisipkan iklan atau memangkas fitur. | *"ad-supported", "paying for ads", "shrinkflation", "not worth it anymore", "nickel and diming"* | Terbelah antara **`Dissatisfied`** (merasa dikhianati) dan **`Resigned / Lock-in`**. |
| **3. Ecosystem-Locked Professionals**<br>*(Kalangan Menengah-Atas)* | Pekerja profesional/pengembang yang bergantung pada perangkat lunak industri (Adobe, Cloud, AI tools) dengan biaya pindah (*switching cost*) tinggi. | *"locked in", "vendor lock-in", "workflow", "monopoly", "no alternative", "forced to pay"* | Mengkritik kebijakan vendor namun tetap membayar (**`Resigned / Lock-in`**). |
| **4. High-End / Premium Adopters**<br>*(Kalangan Atas / Tidak Sensitif Harga)* | Pengguna dengan daya beli tinggi yang memprioritaskan kualitas, bebas iklan, dan perlindungan privasi dibandingkan harga. | *"worth every penny", "happy to pay", "ad-free", "privacy", "enterprise", "Kagi", "family plan"* | Mendukung model langganan berkualitas (**`Satisfied`**). |

### 2.3 Relevansi Konteks Indonesia (*Emerging Market Implications*)
Pada bagian pembahasan (*Discussion & Managerial Implications*) di paper konferensi, temuan empiris dari segmen *Budget-Conscious* dan *Value-Seeking Middle Tier* digunakan untuk merumuskan implikasi strategis bagi pasar berkembang seperti **Indonesia**, di mana perbedaan paritas daya beli (*Purchasing Power Parity*), ketergantungan pada perangkat lunak global berdenominasi Dolar AS, dan kenaikan pajak digital memperparah dampak *subscription fatigue*.

---

## 3. Taksonomi Label Sentimen / Stance (4 Kelas)

Untuk menjaga objektivitas pelabelan dan memastikan skor **Cohen's $\kappa \ge 0.60$**, setiap komentar diklasifikasikan ke dalam **satu label utama** (*single-label multi-class classification*):

1. **`Dissatisfied` (Negatif / *Anti-Enshittification & Betrayed*)**
   * **Definisi:** Komentar yang mengekspresikan kemarahan, kekecewaan, atau penolakan terhadap kenaikan harga langganan, iklan pada layanan berbayar, penghapusan lisensi beli putus, atau penurunan kualitas layanan. Termasuk pengguna yang menyatakan telah membatalkan (*cancel*) langganannya.
   * **Contoh:** *"Paying $15 a month just to still get unskippable ads and worse search results is a complete scam. I canceled everything yesterday."*
2. **`Satisfied` (Positif / *Value-Driven & Pro-Subscription*)**
   * **Definisi:** Komentar yang menyatakan kepuasan, dukungan, atau pembelaan terhadap model langganan karena dinilai sepadan dengan kualitas, bebas iklan, menjaga privasi, atau mendukung keberlanjutan pengembang (*sustainable business model*).
   * **Contoh:** *"I happily pay $10/month for Kagi because having zero ads and high-signal results saves me hours every week."*
3. **`Resigned/Lock-in` (Campuran / *Pragmatic & Trapped*)**
   * **Definisi:** Komentar yang mengakui bahwa biaya langganan mahal atau kebijakan platform merugikan, tetapi penulis menyatakan tetap bertahan dan membayar karena keterikatan ekosistem (*vendor lock-in*), kebutuhan pekerjaan, atau tingginya biaya migrasi.
   * **Contoh:** *"Adobe's subscription pricing is predatory, yet I have no choice but to keep paying because every client requires native PSD and Premiere files."*
4. **`Neutral` (Netral / *Informational & Analytical*)**
   * **Definisi:** Pertanyaan faktual mengenai skema harga, perbandingan paket, penjelasan teknis/ekonomi tanpa keberpihakan emosi, atau komentar deskriptif netral.
   * **Contoh:** *"Does the annual plan include API access, or is that billed separately per token?"*

---

## 4. Arsitektur Data & Skema Privasi (*Data Collection & Ethics*)

### 4.1 Sumber Data & Keunggulan Teknis
* **Sumber:** Hacker News via **Algolia HN API** (`https://hn.algolia.com/api/v1/`).
* **Alasan Pemilihan:** Gratis, legal untuk riset akademik, tidak memerlukan autentikasi rumit, bebas pemblokiran Cloudflare, kaya akan argumen panjang yang berkualitas tinggi, serta menyediakan struktur relasi balasan (*parent-child reply tree*) untuk analisis jaringan sosial (*Tier 2 Network Analysis*).

### 4.2 Anonimisasi & Etika Data
* Seluruh identitas pengguna (`author` dan `reply_to_author`) dianonimkan secara permanen menggunakan fungsi kriptografi **SHA-256 dengan *Secret Salt*** (`hashlib.sha256(f"{SALT}_{username}")[:16]`).
* Informasi identitas pribadi (*PII*) seperti alamat email dan nomor telepon dihapus menggunakan ekspresi reguler (*Regex*) selama proses pembersihan teks.

### 4.3 Skema Kolom Dataset (`hn_subscription_fatigue_clean.csv`)
| Nama Kolom | Tipe Data | Deskripsi |
| :--- | :--- | :--- |
| `post_id` | `string` | ID unik setiap komentar di Hacker News. |
| `author_id` | `string` | Hash SHA-256 (16 karakter) dari *username* penulis komentar. |
| `timestamp` | `string` | Waktu publikasi komentar dalam format ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`). |
| `text` | `string` | Teks komentar bersih (bebas tag HTML, entitas HTML, dan PII). |
| `parent_id` | `string` | ID komentar atau *story* induk yang dibalas secara langsung. |
| `reply_to_author` | `string` | Hash SHA-256 dari *username* pemilik komentar induk (*untuk konstruksi edge jaringan*). |
| `thread_id` | `string` | ID *thread* utama (*story*) tempat komentar berada. |
| `source_url` | `string` | Tautan langsung menuju komentar asli di Hacker News. |
| `label` | `string` | Label kelas sentimen (`Dissatisfied`, `Satisfied`, `Resigned/Lock-in`, `Neutral`). |

---

## 5. Implementasi Kode Python: *Data Scraper & Cleaner*

Simpan dan jalankan kode berikut di lingkungan Python (Google Colab / Jupyter Notebook) untuk menarik dataset bersih sesuai batas waktu dan kata kunci riset:

```python
import requests
import hashlib
import html
import re
import time
import pandas as pd

# Konfigurasi Privasi & Rentang Waktu
SECRET_SALT = "smm_group2_subscription_fatigue_2026"
START_TS = 1735689600  # 1 Jan 2025 00:00:00 UTC
END_TS = 1796947199    # 10 Dec 2026 23:59:59 UTC

def hash_author(username: str) -> str | None:
    """Mengubah username menjadi hash SHA-256 terenkripsi salt untuk menjaga privasi."""
    if not username:
        return None
    salted = f"{SECRET_SALT}_{username}".encode("utf-8")
    return hashlib.sha256(salted).hexdigest()[:16]

def clean_text(raw_html: str) -> str:
    """Membersihkan tag HTML, karakter escape, spasi berlebih, serta menyensor PII."""
    if not raw_html:
        return ""
    text = html.unescape(raw_html)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\S+@\S+\.\S+", "[EMAIL_REMOVED]", text)
    text = re.sub(r"\+?\d[\d\s\-]{8,}\d", "[PHONE_REMOVED]", text)
    return re.sub(r"\s+", " ", text).strip()

# Kata kunci pencarian spesifik tema Subscription Fatigue & Ownership
KEYWORDS = [
    "subscription fatigue",
    "own nothing",
    "you will own nothing",
    "perpetual license",
    "price increase",
    "ads on paid",
    "cancel subscription",
    "paywall",
    "enshittification"
]

# Filter judul thread untuk menjamin relevansi 100% dengan model bisnis langganan
REQUIRED_TITLE_TERMS = [
    "subscri", "pricing", "price", "tier", "paywall", "ad-supported", "ads",
    "netflix", "spotify", "youtube", "adobe", "icloud", "google one", "kagi",
    "enshittif", "monetiz", "fee", "cost", "cancel", "churn", "free tier",
    "own nothing", "perpetual", "license"
]

def scrape_hacker_news() -> pd.DataFrame:
    valid_stories = {}

    print("[1/3] Mencari thread relevan di Hacker News...")
    for kw in KEYWORDS:
        url = "https://hn.algolia.com/api/v1/search"
        params = {
            "query": kw,
            "tags": "story",
            "numericFilters": f"created_at_i>={START_TS},created_at_i<={END_TS},num_comments>=80",
            "hitsPerPage": 40
        }
        res = requests.get(url, params=params, timeout=15).json()
        for hit in res.get("hits", []):
            title = hit.get("title", "").lower()
            if any(term in title for term in REQUIRED_TITLE_TERMS):
                valid_stories[hit["objectID"]] = hit.get("title")
        time.sleep(0.5)

    print(f"      Ditemukan {len(valid_stories)} thread tervalidasi.")

    all_rows = []

    def extract_comments(node: dict, thread_id: str, parent_author: str = None):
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
                    "label": ""
                })
            extract_comments(child, thread_id, parent_author=author)

    print("[2/3] Mengunduh pohon komentar dari setiap thread...")
    for sid in valid_stories.keys():
        try:
            data = requests.get(f"https://hn.algolia.com/api/v1/items/{sid}", timeout=15).json()
            extract_comments(data, thread_id=sid, parent_author=data.get("author"))
            time.sleep(0.4)
        except Exception as e:
            print(f"      Gagal mengambil thread {sid}: {e}")

    print("[3/3] Melakukan deduplikasi dan filter panjang teks...")
    df = pd.DataFrame(all_rows).drop_duplicates(subset=["post_id"])
    df = df[df["text"].str.len() >= 25].reset_index(drop=True)
    return df

if __name__ == "__main__":
    df_clean = scrape_hacker_news()
    output_file = "hn_subscription_fatigue_clean.csv"
    df_clean.to_csv(output_file, index=False)
    print(f"Selesai! Total {len(df_clean):,} komentar bersih tersimpan di '{output_file}'.")
```

---

## 6. Rencana Pipeline Eksperimen & Pembagian Tugas (*Roadmap Handover*)

Untuk memenuhi seluruh kriteria evaluasi kelompok (3 anggota), tahapan eksekusi dibagi menjadi 5 fase terstruktur:

### Fase 1: Anotasi & Validasi Reliabilitas (*Inter-Annotator Agreement*)
* Mengambil **300 sampel acak** dari `hn_subscription_fatigue_clean.csv`.
* **Anggota 1 & Anggota 2** melabeli 300 sampel yang sama secara terpisah (*blind annotation*) berpedoman pada *Written Labelling Guideline*.
* Menghitung skor **Cohen's $\kappa$** menggunakan `sklearn.metrics.cohen_kappa_score`. Jika $\kappa < 0.60$, dilakukan diskusi rekonsiliasi aturan dan pelabelan ulang hingga tercapai $\kappa \ge 0.60$.

### Fase 2: Pemodelan Klasifikasi 4 Arsitektur (*Model Benchmarking*)
Data berlabel dibagi secara *stratified* menjadi **70% Train / 15% Validation / 15% Test** sebelum ekstraksi fitur untuk mencegah *data leakage*:
1. **Model 1 (Classical ML):** TF-IDF (`ngram_range=(1,2)`) + Linear SVM / Logistic Regression (dengan `class_weight='balanced'`).
2. **Model 2 (Deep Learning / RNN):** Pretrained Word Embeddings + Bidirectional LSTM (**BiLSTM**).
3. **Model 3 (Transformer 1):** Fine-tuned **`roberta-base`** (unggul dalam menangkap sarkasme dan nuansa emosi media sosial).
4. **Model 4 (Transformer 2):** Fine-tuned **`microsoft/deberta-v3-base`** (unggul dalam memahami relasi konteks panjang pada argumen ekonomi/teknologi).
* **Metrik Evaluasi:** Macro-F1, Weighted-F1, Precision, Recall per kelas, Confusion Matrix, serta **Error Analysis** pada minimal 10 contoh salah prediksi.

### Fase 3: Analisis Jaringan & Integrasi Lintas Lapis (*Tier 2 Integration Findings*)
Menggunakan kolom `author_id` dan `reply_to_author` untuk membangun grafik interaksi terarah (*directed reply network* menggunakan `NetworkX`), lalu menghasilkan **2 Temuan Integrasi** untuk paper ALP:
* **Integration Finding 1 (*Sentiment $\times$ Price-Sensitivity Segments*):** Menyilangkan hasil prediksi sentimen terhadap 4 lapisan daya beli konsumen (*Budget, Middle, Ecosystem-Locked, High-End*) untuk membuktikan perbedaan pemicu *subscription fatigue*.
* **Integration Finding 2 (*Sentiment $\times$ Network Virality & Temporal Dynamics*):** Menganalisis apakah komentar bersentimen `Dissatisfied` memicu rantai balasan (*reply depth* dan *in-degree centrality*) yang jauh lebih tinggi dibandingkan sentimen `Satisfied` atau `Neutral`.

### Fase 4: Pengembangan Aplikasi Demo (AFL 3)
* Membangun antarmuka web interaktif (menggunakan **Streamlit** atau **Gradio**) yang memuat bobot model terbaik (*best-performing Transformer*) beserta pemeta segmen daya beli.
* Mendukung dua mode input wajib:
  1. **Single Post Input:** Pengguna mengetik/menempel satu komentar dan langsung mendapatkan prediksi sentimen, skor probabilitas tiap kelas, serta deteksi segmen sensitivitas harga.
  2. **Post / Thread Link Input:** Pengguna memasukkan tautan *thread* Hacker News (`https://news.ycombinator.com/item?id=...`), lalu sistem otomatis menarik seluruh komentar melalui API, memprediksi sentimen massal, dan menampilkan grafik distribusi sentimen serta grafik jaringan balasan.

### Fase 5: Penulisan Paper Konferensi (ALP)
Menyusun naskah akademik standar IEEE/ACM yang mencakup: *Abstract, Introduction (Hook: "You Will Own Nothing and Be Happy"), Related Work, Methodology (Data Collection, Privacy Hashing, Labelling Guideline, 4-Model Setup), Experimental Results & Error Analysis, Discussion (Emerging Market / Indonesia Implications), Limitations, dan Conclusion*.