# Labelling Guideline — 4-Class Stance Classification on Hacker News Subscription Fatigue

**Project:** Hacker News Subscription Fatigue & SaaS Vendor Lock-In (`ISB02306504 - Social Media Mining`)  
**Annotators:** Stephen (`Annotator 1`) & Maxwell (`Annotator 2`), adjudicated with Lennard Lucius Huang  
**Target Agreement:** Cohen's Kappa `κ >= 0.60` (Substantial Agreement)

---

## 1. Class Definitions & Examples

### 1. `Dissatisfied`
**Definition:** The commenter expresses explicit frustration, anger, disappointment, criticism of subscription pricing/price hikes, *enshittification* (e.g., ads on paid tiers, degraded quality, dark patterns), or states an intent to cancel, boycott, or switch away from a subscription/SaaS product.

**Examples:**
- *"Adobe's cancellation fee is a complete scam. I finally ditched Creative Cloud for Affinity and never looked back."*
- *"Paying \$20/month just to still see 'promoted' tiers and AI upsells in the UI is peak enshittification."*
- *"They tripled our enterprise renewal quote overnight with zero new features. We're migrating off by Q3."*

### 2. `Satisfied`
**Definition:** The commenter positively endorses a subscription or SaaS model, defends recurring pricing as fair/sustainable for ongoing maintenance, praises ad-free or high-value paid experiences, or expresses willingness to pay for quality software.

**Examples:**
- *"Honestly, \$10/month for Fastmail is worth every penny—zero ads, rock-solid reliability, and no tracking."*
- *"Developers need to eat. I'd much rather pay a predictable annual subscription than watch a tool get abandoned or sold to ad-tech."*
- *"JetBrains' fallback license model is actually super fair; you keep what you paid for even if you stop renewing."*

### 3. `Resigned/Lock-in`
**Definition:** The commenter expresses dissatisfaction, reluctance, or awareness of high switching costs / vendor lock-in, **yet continues paying** (or feels trapped) due to workplace requirements, proprietary file formats, ecosystem dependency, or lack of viable alternatives.

**Examples:**
- *"I hate paying Salesforce every year, but our entire CRM and compliance workflow is welded to it—migrating would take 18 months."*
- *"We complain about AWS egress fees constantly, yet realistically we're stuck with them because the team knows the stack."*
- *"Microsoft 365 is bloated and overpriced, but every client sends `.docx` and Teams invites, so cancelling isn't an option."*

### 4. `Neutral`
**Definition:** Objective technical explanations, factual product/pricing comparisons, economic observations, historical context, or genuine questions **without** an emotional stance or personal endorsement/rejection of the subscription model.

**Examples:**
- *"SaaS gross margins typically sit around 75–80% before sales and marketing expenses."*
- *"Does anyone know if Notion's export tool preserves relational database links when converting to Markdown?"*
- *"In 2013, Adobe transitioned Creative Suite from perpetual licenses to Creative Cloud."*

---

## 2. Rules for Hard & Ambiguous Cases

1. **Sarcasm / Irony:** Label by the **intended underlying stance**, not the literal words.  
   - Example: *"Oh great, another \$15/month 'pro' tier just to export a CSV, truly innovative!"* → **`Dissatisfied`**.
2. **Mixed Opinions (Dissatisfied + Still Paying):**
   - If the user criticizes price/quality **and** explicitly says they **keep paying / cannot leave** due to lock-in, workflow, or lack of alternatives → **`Resigned/Lock-in`**.
   - If the user criticizes **and** says they cancelled or switched away → **`Dissatisfied`**.
   - If the user praises the product overall with a minor nitpick (*"Love 1Password, wish the Linux app used less RAM"*) → **`Satisfied`**.
3. **Questions:**
   - Purely informational questions (*"How much does Linear cost per seat?"*) → **`Neutral`**.
   - Rhetorical/frustrated questions (*"Why am I paying \$30/month for a glorified note app?"*) → **`Dissatisfied`**.
4. **Off-Topic or Purely Technical Tangent:**
   - Comments discussing unrelated programming details (e.g., CSS grid, Rust borrow checker) without addressing subscriptions, pricing, or vendor lock-in → **`Neutral`**.
5. **LLM Pre-Labelling Rule:**
   - Automated labels (`facebook/bart-large-mnli`, `llama3.1:8b`, `qwen2.5-coder:7b`) are **silver/reference signals only**. Every row in the 300-row Gold Test Set is independently verified by human annotators.

---

## 3. Decision Tree Cepat 4 Langkah (Anti-Bingung)

Gunakan urutan pertanyaan berikut saat melabeli setiap komentar:

1. **Apakah ada keluhan, kritik harga/iklan/*enshittification*, sarkasme negatif, atau niat berhenti berlangganan?**
   - Jika **YA**, lanjut ke **Langkah 2**.
   - Jika **TIDAK**, lanjut ke **Langkah 3**.
2. **Apakah penulis secara eksplisit menyatakan *tetap membayar / terjebak* karena *vendor lock-in*, format file, atau tuntutan kerja?**
   - Jika **YA** → **`Resigned/Lock-in`**
   - Jika **TIDAK** (atau sudah membatalkan / pindah ke alternatif) → **`Dissatisfied`**
3. **Apakah penulis memuji kualitas, membela model langganan, atau menyatakan langganannya *worth it* / bebas iklan?**
   - Jika **YA** → **`Satisfied`**
   - Jika **TIDAK** → **`Neutral`** *(fakta teknis, perbandingan harga objektif, pertanyaan netral, atau komentar off-topic)*.

---

## 4. Diagnosis Ronde 1 & Protokol Relabeling Ronde 2 (`κ = 0.3461` → `>= 0.70`)

### A. Diagnosis Ketidaksepakatan Ronde 1
- **Skor Ronde 1:** `Cohen's Kappa (κ) = 0.3461` (*Fair Agreement*), `Raw Percent Agreement = 71.67%` (`215/300` sepakat, `85/300` berbeda).
- **Sumber Utama Perbedaan (67% dari seluruh kasus berbeda):**
  - **42 baris:** Stephen melabeli `Dissatisfied`, Maxwell melabeli `Neutral` (batas kritik halus/sarkasme vs fakta).
  - **15 baris:** Stephen melabeli `Satisfied`, Maxwell melabeli `Neutral` (batas pujian halus vs deskripsi produk).
  - **9 baris:** Stephen `Neutral`, Maxwell `Satisfied`; **6 baris:** Stephen `Neutral`, Maxwell `Dissatisfied`.

| Stephen \ Maxwell | `Dissatisfied` | `Satisfied` | `Resigned/Lock-in` | `Neutral` |
| :--- | :---: | :---: | :---: | :---: |
| **`Dissatisfied`** | **20** | 2 | 2 | **42** |
| **`Satisfied`** | 0 | **10** | 0 | **15** |
| **`Resigned/Lock-in`** | 1 | 1 | **3** | 4 |
| **`Neutral`** | 6 | 9 | 3 | **182** |

### B. SOP Eksekusi Ronde 2 (Target: `κ >= 0.70`)
1. **Kalibrasi Guideline Bersama (10 menit):** Stephen dan Maxwell meninjau ~15–20 contoh baris berbeda di `gold_300_round2_template.csv` menggunakan **Decision Tree Langkah 1–3** di atas agar persepsi batas `Neutral` vs `Dissatisfied`/`Satisfied` seragam.
2. **Siapkan 2 File Independen:** Salin `gold_300_round2_template.csv` menjadi:
   - `step_flag_round2.csv` (Stephen mengisi kolom `manual_label`)
   - `maxwell_flag_round2.csv` (Maxwell mengisi kolom `manual_label`)
3. **Pelabelan Independen:** Masing-masing mengisi kolom `manual_label` dengan salah satu dari 4 label valid (`Dissatisfied`, `Satisfied`, `Resigned/Lock-in`, `Neutral`) secara mandiri (tidak menyontek per baris). Menurunkan ketidaksepakatan dari `85` menjadi `<= 35–40` baris akan mendorong skor `κ >= 0.70`.
4. **Jalankan Audit & Sinkronisasi Otomatis:** Simpan kedua file di folder `ALP`, lalu jalankan:
   ```powershell
   & 'C:\Users\lenna\AppData\Local\Python\pythoncore-3.14-64\python.exe' 04_finalize_gold_and_audit.py
   ```
   Skrip otomatis menghitung `κ` Ronde 2, menyimpan kedua ronde (`Ronde 1: 0.3461` dan `Ronde 2: >= 0.70`) ke `pipeline_manifest.json`, dan memperbarui `gold_300_final.csv`. Jika `final_gold_label` berubah, jalankan ulang `05b_train_missing_and_eval.py` dan `06_sna_discourse_analysis.py`.
