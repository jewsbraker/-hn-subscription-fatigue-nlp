# Data Dictionary — Hacker News Subscription Fatigue Dataset

This data dictionary describes the anonymised dataset files submitted for `ISB02306504 - Social Media Mining (AFL 3 & ALP)`.

## 1. Main Collected & Anonymised Dataset (`hn_subscription_fatigue_labeled.csv`)

- **Rows:** 23,526 deduplicated public comments across 98 Hacker News threads
- **Collection Method:** Algolia Hacker News Search API (`01_scrape_data.py`)
- **Privacy & Anonymisation:** Raw usernames are replaced with deterministic salted hashes (`author_id`, `reply_to_author`). Phone numbers, email addresses, and personal profile links are scrubbed from `text`.

| Column Name | Data Type | Description | Required by Brief |
| :--- | :--- | :--- | :---: |
| `post_id` | String / Int | Unique Hacker News comment ID (`objectID`). | Yes |
| `author_id` | String (16-char hex) | Salted hash of the commenter's HN username (no raw usernames). | Yes |
| `timestamp` | String (ISO-8601 UTC) | Posting date and time with UTC time zone (`+00:00` / `Z`). | Yes |
| `text` | String | HTML-sanitised, PII-scrubbed original comment text. | Yes |
| `parent_id` | String / Int | `post_id` of the parent comment or story being replied to. | Yes (3–4 students) |
| `reply_to_author` | String (16-char hex) | Salted hash of the parent comment's author (empty if replying to top-level story/unknown). | Yes (3–4 students) |
| `thread_id` | String / Int | Root Hacker News story ID (`story_id`) the comment belongs to. | Yes |
| `source_url` | String (URL) | Public Hacker News thread URL (`https://news.ycombinator.com/item?id=...`). | Yes |
| `label` | String | Silver stance label assigned by `facebook/bart-large-mnli` (`Dissatisfied`, `Satisfied`, `Resigned/Lock-in`, `Neutral`). | Yes |
| `label_confidence` | Float (`0.0–1.0`) | Zero-shot NLI confidence score for the assigned `label`. | Auxiliary |

---

## 2. Human-Verified Gold Test Set (`gold_300_final.csv`)

- **Rows:** 300 stratified comments (100% excluded from `hn_training_balanced.csv` to prevent data leakage).

| Column Name | Data Type | Description |
| :--- | :--- | :--- |
| `post_id` | String / Int | Unique Hacker News comment ID matching the main dataset. |
| `text` | String | PII-scrubbed comment text. |
| `source_url` | String (URL) | Public Hacker News thread URL. |
| `label` | String | Silver auto-label (`facebook/bart-large-mnli`) merged for LLM–human agreement audit. |
| `stephen_label` | String | Independent label from Annotator 1 (Stephen). |
| `maxwell_label` | String | Independent label from Annotator 2 (Maxwell). |
| `final_gold_label` | String | Adjudicated human gold label used as the held-out test ground truth. |

---

## 3. Leakage-Free Balanced Training Pool (`hn_training_balanced.csv`)

- **Rows:** ~7,766 comments (with all 300 `gold_300_final.csv` `post_id`s removed; majority class `Neutral` capped at 3,500 rows).
- **Target Column:** `label` (`Dissatisfied`, `Satisfied`, `Resigned/Lock-in`, `Neutral`).
