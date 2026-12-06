# Problem A — The Reconciler

> **Offline, single-core entity resolution across 50,000 × 50,000 company register records in ~20 seconds (`0.9698` OOF F1).**

---

## Architecture Overview

```mermaid
flowchart LR
    A["register_a.csv (50,000 rows)"] --> N["ASCII Normalization & Field Repair"]
    B["register_b.csv (50,000 rows)"] --> N
    N --> IDF["Corpus Token IDF"]
    N --> BLK["Multi-Pass Blocking"]
    BLK -->|"180,649 pairs (96.42% recall)"| FEAT["25 Pairwise + Graph Features"]
    IDF --> FEAT
    FEAT --> HGB["HistGradientBoostingClassifier (295 KB)"]
    HGB -->|"prob >= 0.30"| OUT["matches.csv (31,407 pairs)"]
```

The pipeline is built to handle messy cross-jurisdictional corporate registries **without internet access** and **on 1 CPU core**:

- **Unicode, entity-type & typo resilience**: Transliterates Unicode to ASCII (`_to_ascii`), strips canonical international legal suffixes (`Pte./Pty. Ltd.`, `G.m.b.H.`, `S.A.R.L.`, `S.A.S.`, `S.p.A.`, `Sdn. Bhd.`, `Sp. z o.o.`, `Aktiengesellschaft`, `Kabushiki Kaisha`, plus glued suffixes like `PteLtd`), expands domain abbreviations (`Intl.`, `O/S`, `Bros.`, `Engg.`, `Infra.`, `Pharma.`), and collapses doubled-character typos (`Infrastruucture` → `Infrastructure`).
- **Location & calendar-date repair**: Repairs swapped `city` / `address_line` fields, matches 3-letter city codes (`SIN`, `BIR`, `KOL`) via prefix logic, resolves `DD/MM/YYYY` vs `MM/DD/YYYY` ambiguity, and validates calendar dates via `datetime.date` (filtering placeholders like `0000-00-00` and invalid dates like `31/02/1990`).
- **Unseen-register safety (`registry_ref`)**: `registry_ref` is treated strictly as a **bonus-only** match signal (`1.0` if equal, `0.0` otherwise, excluded from `meta_conflict_count`) so hidden test files with independent per-register reference IDs are never penalized.
- **Renamed & nameless company rescue**: Even when a company changes its name completely or has a blank `name`, guarded rescue blocks on `registry_ref` digits, street `address_line`, and `(jurisdiction, incorporated_date)` recover the match.
- **Many-to-many aware**: `sample_key.csv` contains legitimate 1-to-many and many-to-1 links (e.g., 66 A-records match 2–3 B-records), so thresholding is applied directly without forced 1-to-1 bipartite pruning.

---

## Measured Performance

Evaluated with **5-fold Group CV** grouped strictly across all **2,500 A-records** in `sample_key.csv` (`1,649` positive pairs, `920` unmatched A-records) against the full `50,000`-row `register_b.csv` candidate space:

| Configuration | Precision | Recall | F1 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| LogisticRegression Baseline (`tau = 0.74`) | `0.9849` | `0.9521` | `0.9682` | Median-imputed + scaled linear baseline |
| **HGBC 5-Fold Mean (nested `tau`)** | **`0.9861`** | **`0.9544`** | **`0.9700 ± 0.0067`** | `max_iter=250`, `min_samples_leaf=5` |
| **HGBC OOF (`median tau = 0.30`)** | **`0.9862`** | **`0.9539`** | **`0.9698`** | `1,573 TP`, `22 FP`, `76 FN` (incl. `59` unblocked) |
| **Ablation: `registry_ref` Masked** | **`0.9868`** | **`0.9515`** | **`0.9688`** | Confirms robustness without shared ref IDs |
| **Reported Conservative Target (`claims.json`)** | **`0.98`** | **`0.94`** | **`0.96`** | Accounts for ~1.0-pt unseen distribution margin |

> [!NOTE]
> **Why Recall caps near ~96.4%**: Roughly `3.6%` (`59 / 1,649`) of positive pairs in `sample_key.csv` are company renames or blank-name records whose identifying attributes (`address_line`, `incorporated`, `registry_ref`) were independently masked in one file, leaving only coarse shared attributes like `(jurisdiction, legal_form)` that collide with hundreds of unrelated companies.

### Runtime & Resource Budget (1 CPU Core)

| Metric | Measured Value | Budget |
| :--- | :---: | :---: |
| Full `50,000 × 50,000` Inference (`reconcile.py`) | **20.14s** | `< 90s` |
| Candidate Pairs Evaluated | **180,649** (`96.42%` blocking recall) | — |
| Model Artifact Size (`model.joblib`) | **295.1 KB** | Offline bundle |
| Output Pairs (`matches.csv`) | **31,407** (`check_format.py`: `OK`) | Headerless CSV |

---

## Feature Breakdown (25 Features)

| Group | Features (`0..24`) | Purpose |
| :--- | :--- | :--- |
| **Name Similarity (`0..11`)** | `both_names_present_count`, `dedup_exact`, `core_char3_jaccard`, `core_char3_containment`, `prefix_truncation`, `dedup_seq_ratio`, `tok_idf_jaccard`, `tok_idf_diff_sum`, `tok_sym_diff_count`, `first_tok_match`, `last_tok_match`, `dedup_len_ratio` | Captures exact/dedup matches, char-3gram overlap, truncated names, IDF-weighted word differences, and `SequenceMatcher.ratio()` edit distance. |
| **Structured Attributes (`12..18`)** | `legal_form_match`, `jur_match`, `city_match`, `street_match`, `inc_year_match`, `inc_ymd_match`, `ref_match` | Match/missing/conflict signals across legal form, jurisdiction, city/3-letter code, street address, incorporation year/date, plus bonus-only `ref_match`. |
| **Graph Competition (`19..22`)** | `comp_max_a_gap`, `comp_max_b_gap`, `comp_log_cnt_a`, `comp_log_cnt_b` | Measures whether a candidate is the strongest match for `A` and `B` in the candidate graph and how crowded each node's neighborhood is. |
| **Consistency Totals (`23..24`)** | `meta_conflict_count`, `meta_support_count` | Aggregate counts of conflicting (excluding `ref_match`) vs. corroborating non-name attributes to accept renamed companies cleanly while rejecting address/date coincidences. |

---

## Repository Layout

```text
problem_a/
├── features.py        # Shared normalization, char-3gram-filtered blocking, and 25 features
├── train.py           # 5-fold 2,500-group CV training and model.joblib export
├── reconcile.py       # Offline single-thread inference entrypoint
├── model.joblib       # Trained HistGradientBoostingClassifier (295 KB)
├── run.sh             # Single-command Linux runner (LF line endings)
├── requirements.txt   # Minimal offline Python dependencies
├── SETUP.md           # Clean-Linux installation & offline wheelhouse steps
├── README.md          # Architecture, benchmarks, and usage guide
├── check_format.py    # Output format validator
├── register_a.csv     # Input register A (50,000 rows)
├── register_b.csv     # Input register B (50,000 rows)
├── sample_key.csv     # Ground-truth sample (2,500 A records, 1,649 pairs)
├── matches.csv        # Generated matches for register_a.csv & register_b.csv
└── claims.json        # Expected Precision / Recall / F1 and measurement notes
```

---

## Quickstart

```bash
# 1. Install minimal dependencies (or use offline wheelhouse per SETUP.md)
pip install -r requirements.txt

# 2. Run offline single-core reconciliation
chmod +x run.sh
./run.sh register_a.csv register_b.csv matches.csv

# 3. Validate output format
python3 check_format.py matches.csv
```

To re-train `model.joblib` from scratch (~23s):

```bash
python3 train.py register_a.csv register_b.csv sample_key.csv
```
