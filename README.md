<div align="center">

# Solvendo Internship 2026 — Solutions & Evaluation Suite

**End-to-End Offline Entity Resolution (`Problem A`) & Calibrated Geopolitical Claim Verification (`Problem B`)**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Problem A](https://img.shields.io/badge/Problem%20A%20CV%20F1-0.9700-16A34A?style=for-the-badge)](#problem-a--the-reconciler)
[![Problem A Runtime](https://img.shields.io/badge/Single--Core%20Runtime-20.14s%20%2F%2090s-0EA5E9?style=for-the-badge)](#problem-a--the-reconciler)
[![Problem B](https://img.shields.io/badge/Problem%20B%20Brier-0.086-7C3AED?style=for-the-badge)](#problem-b--the-verifier)
[![Format Checks](https://img.shields.io/badge/Format%20Checkers-Passing-22C55E?style=for-the-badge)](#verification--quick-start)

[Executive Summary](#executive-summary) · [Problem A: The Reconciler](#problem-a--the-reconciler) · [Problem B: The Verifier](#problem-b--the-verifier) · [Repository Layout](#repository-layout) · [Verification & Quick Start](#verification--quick-start)

</div>

---

## Executive Summary

| Track | Objective | Constraints | Expected / Measured Result | Primary Entrypoint |
| :--- | :--- | :--- | :--- | :--- |
| **Problem A — The Reconciler** | Reconcile `50,000 × 50,000` messy company records | `< 90s`, `1 CPU core`, offline, unseen data | **OOF F1 `0.9698`** (`0.9862` P / `0.9539` R) · Claimed **`0.96` F1** · **`20.14s`** | [`problem_a/run.sh`](problem_a/run.sh) |
| **Problem B — The Verifier** | Audit 30 geopolitical claims as of `2026-12-04` | Official primary documents only, 3-class Brier score | **Expected Correct `28.59 / 30`** · **Expected Brier `0.086`** | [`problem_b/answers.json`](problem_b/answers.json) |

---

## Problem A — The Reconciler

Reconciles corporate registry entries across noisy formats, typos, abbreviations, swapped fields, ambiguous dates, and complete company renames on **1 CPU core** with **zero network access**.

### Pipeline Architecture

```mermaid
flowchart LR
    A["register_a.csv (50k)"] --> P["ASCII Norm & Field Repair"]
    B["register_b.csv (50k)"] --> P
    P --> IDF["Corpus Token IDF"]
    P --> BLK["Multi-Pass Blocking"]
    BLK -->|"180,649 pairs (96.42% recall)"| F["25 Pairwise & Graph Features"]
    IDF --> F
    F --> M["HistGradientBoostingClassifier (295 KB)"]
    M -->|"prob >= 0.30"| O["matches.csv (31,407 pairs)"]
```

### Key Design Choices

- **Unicode, Legal Suffix & Typo Resilience (`features.py`)**: NFKD → ASCII transliteration (`_to_ascii`), stripping of international legal suffixes (`Pte./Pty. Ltd.`, `G.m.b.H.`, `S.A.R.L.`, `S.A.S.`, `S.p.A.`, `Sdn. Bhd.`, `Sp. z o.o.`, `Aktiengesellschaft`, `Kabushiki Kaisha`), glued suffix splitting (`PteLtd`, `PvtLtd`, `CoLtd`), domain abbreviation expansion (`Intl.`, `O/S`, `Bros.`, `Engg.`, `Infra.`, `Pharma.`), and consecutive duplicate character collapsing (`DEDUP_CHARS`) to absorb doubled-letter typos.
- **Location & Calendar Repair**: Repairs swapped `city` / `address_line` fields, matches 3-letter city codes (`SIN`, `BIR`, `KOL`) via prefix matching, resolves `DD/MM/YYYY` vs. `MM/DD/YYYY` ambiguity, and rejects placeholder/impossible dates (`0000-00-00`, `31/02/1990`) via `datetime.date`.
- **Guarded Rescue Blocks for Renamed / Blank-Name Entities**: Recovers renamed or nameless matches via `registry_ref` digits, normalized street `address_line`, and `(jurisdiction, incorporated_date)` without pulling in unconstrained date collisions.
- **Unseen-Register Safety (`registry_ref`)**: `registry_ref` is encoded strictly as a **bonus-only** feature (`1.0` if equal, `0.0` otherwise) and excluded from `meta_conflict_count`, ensuring held-out files with independent reference IDs suffer zero penalty (`0.9688` OOF F1 even when `registry_ref` is completely masked).
- **Many-to-Many Graph Awareness**: `sample_key.csv` includes legitimate 1-to-many and many-to-1 links, so candidate scoring uses full-graph competition features (`max_a - s`, `max_b - s`, `log1p(cnt_a)`, `log1p(cnt_b)`) without forced 1-to-1 matching.

<details>
<summary><b>Click to expand: 5-Fold Group CV & Ablation Benchmarks</b></summary>

Evaluated strictly across all **2,500 A-records** in `sample_key.csv` (`1,649` positive pairs, `920` unmatched A-records) against all `50,000` rows in `register_b.csv`, counting all `59` unblocked positives in the recall denominator:

| Experiment | Precision | Recall | F1 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `LogisticRegression` Baseline (`tau = 0.74`) | `0.9849` | `0.9521` | `0.9682` | Median-imputed + scaled baseline |
| **HGBC 5-Fold Mean (nested per-fold `tau`)** | **`0.9861`** | **`0.9544`** | **`0.9700 ± 0.0067`** | `max_iter=250`, `min_samples_leaf=5` |
| **HGBC Out-of-Fold (`median tau = 0.30`)** | **`0.9862`** | **`0.9539`** | **`0.9698`** | `1,573 TP`, `22 FP`, `76 FN` |
| **Ablation: `registry_ref` Masked** | **`0.9868`** | **`0.9515`** | **`0.9688`** | Only `-0.0010` F1 change |
| **Conservative Claim (`problem_a/claims.json`)** | **`0.98`** | **`0.94`** | **`0.96`** | ~1.0-pt generalization margin |

</details>

<details>
<summary><b>Click to expand: All 25 Pairwise & Competition Features</b></summary>

| Index | Feature | Category | Description |
| :---: | :--- | :--- | :--- |
| `0` | `both_names_present_count` | Name | Count (`0/1/2`) of records with non-empty normalized names |
| `1` | `dedup_exact` | Name | Exact equality on deduplicated spaceless core name |
| `2` | `core_char3_jaccard` | Name | Character 3-gram Jaccard similarity |
| `3` | `core_char3_containment` | Name | Character 3-gram containment over shorter string |
| `4` | `prefix_truncation` | Name | `1.0` if shorter core name is an exact prefix of the longer |
| `5` | `dedup_seq_ratio` | Name | `SequenceMatcher.ratio()` over deduplicated core strings |
| `6` | `tok_idf_jaccard` | Name | IDF-weighted core token Jaccard similarity |
| `7` | `tok_idf_diff_sum` | Name | Total IDF weight of symmetric-difference tokens |
| `8` | `tok_sym_diff_count` | Name | Count of differing core tokens |
| `9` | `first_tok_match` | Name | Exact (`1.0`) or 4-char prefix (`0.5`) first-token match |
| `10` | `last_tok_match` | Name | Exact (`1.0`) or prefix (`0.5`) last-token match |
| `11` | `dedup_len_ratio` | Name | `min(len_a, len_b) / max(len_a, len_b)` |
| `12` | `legal_form_match` | Structured | Canonical legal form match (`1.0` / `0.0` / `-1.0`) |
| `13` | `jur_match` | Structured | Jurisdiction match (`1.0` / `0.0` / `-1.0`) |
| `14` | `city_match` | Structured | Exact city (`1.0`), 3-letter prefix (`0.8`), missing (`0.0`), conflict (`-1.0`) |
| `15` | `street_match` | Structured | Normalized street address match (`1.0` / `0.0` / `-1.0`) |
| `16` | `inc_year_match` | Structured | Incorporation year match (`1.0` / `0.0` / `-1.0`) |
| `17` | `inc_ymd_match` | Structured | Calendar-validated full date match (`1.0` / `0.0` / `-1.0`) |
| `18` | `ref_match` | Structured | Bonus-only `registry_ref` digit match (`1.0` if equal, else `0.0`) |
| `19` | `comp_max_a_gap` | Graph | `max_B(seq_ratio(A, B)) - seq_ratio(A, B)` |
| `20` | `comp_max_b_gap` | Graph | `max_A(seq_ratio(A, B)) - seq_ratio(A, B)` |
| `21` | `comp_log_cnt_a` | Graph | `log1p(candidate_degree(A))` |
| `22` | `comp_log_cnt_b` | Graph | `log1p(candidate_degree(B))` |
| `23` | `meta_conflict_count` | Summary | Sum of structured conflicts (excluding `ref_match`) |
| `24` | `meta_support_count` | Summary | Sum of corroborating structured matches |

</details>

---

## Problem B — The Verifier

Audits **30 geopolitical claims** (`as_of: 2026-12-04`) strictly against **authoritative primary documents** (UN Treaty Collection depositary notifications, WTO member rosters, NATO member records, certified ICC Rome Statute & BBNJ treaty texts, UNODA, and IAEA official records), scored under the **3-class proper Brier score**.

### Verification Workflow

```mermaid
flowchart TD
    C["30 Claims (as_of: 2026-12-04)"] --> Q{"Is a public primary<br/>document available?"}
    Q -->|"No (internal / closed-door /<br/>confidential / unrecorded)"| U["unverifiable (6 claims)<br/>c = 0.75 – 0.92"]
    Q -->|"Yes (UNTC, WTO, NATO,<br/>Treaty Text, UNODA)"| V{"Does primary text match<br/>claim exactly?"}
    V -->|"Matches exact record"| S["supported (12 claims)<br/>c = 0.80 – 0.98"]
    V -->|"Factual discrepancy"| X["contradicted (12 claims)<br/>c = 0.97 – 0.99"]
    U --> B["Expected Correct: 28.59 / 30<br/>Expected Brier: 0.086"]
    S --> B
    X --> B
```

### Verdict & Calibration Summary

| Verdict | Count | Confidence Range | Mean Confidence | Representative Claims |
| :--- | :---: | :---: | :---: | :--- |
| `supported` | **12** | `0.80 – 0.98` | `0.962` | BBNJ entry into force (`c-01`), Sweden NATO accession (`c-03`), Timor-Leste WTO (`c-11`), TPNW entry into force (`c-15`), US ATT notice (`c-20`) |
| `contradicted` | **12** | `0.97 – 0.99` | `0.980` | WTO 164 vs 166 (`c-02`), Signatory vs Party conflation (`c-05`, `c-17`, `c-26`), Article text errors (`c-09`, `c-19`), US 2nd Paris withdrawal (`c-10`) |
| `unverifiable` | **6** | `0.75 – 0.92` | `0.875` | Internal Hungarian assessment (`c-04`), closed-door WTO views (`c-12`), UN depositary headcount (`c-18`), confidential IAEA annex (`c-23`), withdrawn TPNW draft (`c-27`), BBNJ closed-session count (`c-29`) |
| **Total** | **30** | **`0.75 – 0.99`** | **`0.953`** | **`expected_correct = 28.59`** · **`expected_brier = 0.086`** |

<details>
<summary><b>Click to expand: Notable Contradiction & Calibration Patterns Caught</b></summary>

- **Signatories vs. States Parties Conflation (`c-05`, `c-17`, `c-26`, `c-28`)**: Claims substituted UNTC signatory totals (`137` Rome Statute, `130` ATT, `96` TPNW) for States Parties (`125`, `118`, `75`), or swapped BBNJ signatory figures (`117` vs `145`).
- **Exact Treaty Article Wording (`c-09`, `c-19`)**: Rome Statute Article 126 defines the 60-instrument formula rather than naming `1 July 2002`; BBNJ Agreement Article 68(1) specifies `120 days` after the 60th instrument rather than `60 days`.
- **Temporal & Multi-Event Accuracy (`c-07`, `c-10`, `c-14`, `c-16`, `c-21`)**: Caught the second US Paris Agreement withdrawal effective `27 January 2026` (`c-10`), Tonga's direct accession without signature as the 75th TPNW party (`c-07`, `c-16`), Comoros as 165th WTO member vs Timor-Leste 166th (`c-21`), and Finland (`2023`) vs Sweden (`2024`) NATO dates (`c-14`).
- **Calibrated Confidence Lowering (`c-18`, `c-24`, `c-29`)**: Lowered confidence on `c-24` (`0.80`) where exact signature date granularity could not be confirmed on-page, and on `c-18` (`0.75`) where aggregate UN budget cuts exist publicly without section-level headcount breakdown.

</details>

---

## Repository Layout

```text
<repo-root>/
├── .gitignore
├── .gitattributes
├── README.md
├── problem_a/
│   ├── features.py        # Shared ASCII normalization, multi-pass blocking, 25 features
│   ├── train.py           # 5-fold Group CV across 2,500 sample_key groups -> model.joblib
│   ├── reconcile.py       # Offline single-core inference entrypoint
│   ├── model.joblib       # Trained HistGradientBoostingClassifier (295.1 KB)
│   ├── run.sh             # Single-command Linux runner (LF line endings verified)
│   ├── requirements.txt   # Minimal offline Python dependencies
│   ├── SETUP.md           # Clean-Linux offline setup guide
│   ├── matches.csv        # Generated output (31,407 pairs)
│   └── claims.json        # Expected Precision (0.98) / Recall (0.94) / F1 (0.96)
├── problem_b/
│   ├── answers.json       # 30 primary-source-verified verdicts + calibrated confidences
│   └── claims_check.json  # Expected Correct (28.59) & Expected Brier (0.086)
└── prompt_history/
    └── solvendo_assignment_prompts.txt
```

*(Input datasets, starter checkers, virtual environments, and caches are excluded via [`.gitignore`](.gitignore).)*

---

## Verification & Quick Start

### Problem A (Offline, 1 CPU Core, Linux)

```bash
cd problem_a
pip install -r requirements.txt
chmod +x run.sh
./run.sh register_a.csv register_b.csv matches.csv
```

Verify LF line endings on `run.sh` (when packaging from Windows):

```python
with open("problem_a/run.sh", "rb") as f:
    assert b"\r" not in f.read()
```

### Format Checkers

```bash
# Problem A format check -> OK: matches.csv is well-formed — 31,407 unique pairs.
python3 problem_a/check_format.py problem_a/matches.csv

# Problem B format check -> OK: answers.json is well-formed — 30 answers.
python3 problem_b/check_format.py problem_b/answers.json problem_b/claims.json
```
