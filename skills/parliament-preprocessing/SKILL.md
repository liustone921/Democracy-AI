---
name: parliament-preprocessing
description: Preprocess the Hi!ckathon 2026 parliamentary speech datasets for Comparing Parliaments, with supporting topic and robustness analysis. Use for raw-data audits, conservative text preparation, analysis views, feature eligibility, and validation grouping while preserving prediction IDs.
---

# Parliamentary speech preprocessing

Produce reproducible preprocessing code, processed data, and an audit for the team's project: main Track 2, Comparing Parliaments; supporting Tracks 1 and 3. This skill is a standalone handoff. Do not depend on the original conversation, another agent's temporary files, or an existing notebook.

## Agreed defaults

- Use **2008-01-01 through 2019-12-31 inclusive** for the first Comparing Parliaments analysis. Implement the upper boundary as `date_parsed < 2020-01-01`.
- Preserve all raw files. Write derived outputs to a separate directory. Retain original text, original dates, record identity, and exclusion reasons.
- Separate research views from prediction data. Never remove or reorder official test IDs in the full processed test table.
- Do not globally deduplicate speeches, guess dates, interpret unavailable NRC scores as neutral, or interpret unsupported Italian features as true zeros.
- Implement these defaults without requesting routine decisions again. Report genuine input/schema problems; do not silently invent replacements.
- This is preprocessing, not permission to generate arbitrary emotion labels, train a final model, transcribe external videos, or publish data.

## 1. Discover inputs and establish identity

Resolve paths relative to the project, normally `data/`; accept another supplied raw-data directory. Use Python 3.11. Expected packages are `pandas`, `numpy`, `pyarrow`, `openpyxl`, and `scikit-learn`. Read large CSVs in chunks or otherwise demonstrate bounded memory use. Reuse or create a local project environment; a project `requirement.txt` may supply dependencies. Do not copy another person's virtual environment.

| Input | Role |
| --- | --- |
| `x_train_final.csv` | Training speech records; contains `id`, `clean_text`, `date`, `source` and supplied features |
| `x_test_final.csv` | Official test records; preserve every original `id` in original order |
| `x_Italia.csv` | Additional Italian speeches; no original `id` or `source` column |
| `y_test_zero.csv` | Prediction template; its zero targets are placeholders, not labels |
| `Features_dictionary_EN_FR.xlsx` | Feature definitions, resources, units and fallback conventions |
| `dictionnaire_thematiques_parlement.xlsx` | Multilingual theme vocabulary, including ambiguity annotations |
| `sample_x_test.csv` / `.xlsx` | Diagnostic samples; do not append them as additional speeches |

Record filenames, SHA-256 file hashes, row counts, columns, dtypes, package versions, and configuration. Establish stable identity **before any filtering**:

- `dataset`: original input filename.
- `row_index_raw`: zero-based CSV record position; never reset its meaning after filtering.
- `record_key`: dataset plus `row_index_raw`, unique across all inputs.
- Original `id`, where supplied. Do not manufacture an official Italian ID. A clearly named derived Italian record key is sufficient.
- For Italy, add the derived source label `italia`; preserve existing source labels elsewhere: `assemblee`, `senat`, `uk_commons`, `us_congress`.
- A table row including the header is `row_index_raw + 2`. Physical CSV line numbers can differ when fields contain newlines; use a CSV parser's physical line positions if reporting editor line numbers.

Preserve text strings and raw date strings faithfully, including blank dates. Avoid accidental conversion of literal text such as `NA` into missing speech content. Explicitly parse numeric feature columns and log conversion failures.

## 2. Audit raw values before transformation

Check missing values by column and source, invalid numeric values, infinities, constants, empty text, date validity, duplicate IDs, text repetitions, and feature definitions. Use dictionary units to assess ranges: embedding coordinates may be negative, skewness is signed, and counts, densities, fractions and scores have different scales. Do not globally clip to 0-1 or fill every empty/zero cell.

The following are **reference observations from the inspected raw release**, not targets to force on another version. Recalculate them. Report discrepancies and input hashes; do not delete records to reproduce these counts.

| Raw check | Train | Test | Italy |
| --- | ---: | ---: | ---: |
| Rows | 869896 | 372812 | 438394 |
| Supplied numeric features, excluding identity/text/date/source | 214 | 214 | 214 |
| Missing dates | 0 | 0 | 226 |
| Nonblank invalid dates | 3 | 3 | 0 |
| Video-only notices | 1791 | 7 | 0 |
| Zero NRC matches | 6597 | 1798 | 3307 |
| Empty speech text | 0 | 0 | 0 |
| Text with no letters | 49 | 22 | 5 |
| Text containing URL candidates | 93 | 45 | 37 |
| Rows with confirmed encoding repairs | 14 | 7 | 0 |
| Repeated raw text, excess rows beyond unique texts within each file | 168571 | 65149 | 135297 |

The inspected numeric features had no missing values, infinities, or detected violations of dictionary-checkable bounds. The original train/test IDs were unique and disjoint. There were no exactly identical raw texts between train and test, but **826 test rows** matched training text after NFKC, case and whitespace normalization.

## 3. Parse dates without guessing

Keep `date_raw`. Derive `date_parsed`, `date_missing`, `date_invalid`, and `in_analysis_window` separately. Use an exact `YYYY-MM-DD` format check plus calendar parsing with `errors="coerce"`; a valid-looking string with month `00` is invalid.

Known invalid records, for verification only:

| Dataset | Original id | Raw row index | Raw date |
| --- | ---: | ---: | --- |
| Train | 60336 | 60336 | `2015-00-26` |
| Train | 60337 | 60337 | `2015-00-26` |
| Train | 70087 | 70087 | `2015-00-26` |
| Test | 886851 | 16955 | `2015-00-26` |
| Test | 895748 | 25852 | `2015-00-26` |
| Test | 902123 | 32227 | `2015-00-19` |

Italy's 226 missing dates occupied raw indices 438168-438393 in this release. Their position at the file's end is not evidence of their actual date. Do not forward-fill from 2022, invent a month, or infer speech dates from legislation mentioned in the text.

For the first analysis window:

```python
in_analysis_window = (
    date_parsed.ge("2008-01-01")
    & date_parsed.lt("2020-01-01")
)
```

Retain missing/invalid-date records in the full processed tables and a separate review table. Exclude them from date-dependent research views. Their valid text remains eligible for tasks that do not require dates. Do not automatically apply the research date window to leaderboard training or the full official test table.

## 4. Prepare text conservatively

Keep `clean_text` unchanged and create `text_for_model`. Normalize Unicode to NFC and collapse whitespace. Preserve language, accents, capitalization, negation, punctuation and meaningful bracketed content. Do not apply generic stop-word removal or strip accents across the corpus.

Apply only these context-verified repairs to the new text column:

| Corruption | Repair |
| --- | --- |
| `vis-Ã -vis` | `vis-à-vis` |
| `bric-Ã -brac` | `bric-à-brac` |
| Stray `Â` after sentence-ending punctuation and before an uppercase letter | Remove the marker, keeping one separating space |

The third repair can use `re.sub(r"(?<=[.!?]) Â (?=[A-Z])", " ", text)` after whitespace normalization. Do not remove every `Â`: it can be a legitimate character elsewhere.

Flag additional encoding candidates with a conservative pattern such as `r"Ã.|Â[\s\u00a0]|â[€™œ]"`, replacement characters, or invalid control characters. Review their contexts; do not apply blanket Latin-1/UTF-8 recoding to otherwise valid multilingual text. Log each changed record with its raw text, processed text, rule and identity. The reference release had 21 confirmed repaired records in total.

Add quality metadata:

- `is_blank`, `has_no_letters`, `has_url`, `mojibake_candidate`, `mojibake_repaired`, `unresolved_mojibake`.
- `has_replacement_character`, `has_control_character` excluding normal tabs/newlines.
- Character and whitespace-word counts, including flags for at most 3 and at most 5 words. Name the counting convention; these counts need not equal the original tokenizer-based feature counts.

The no-letter check used in the audit is absence of `r"[^\W\d_]"` under Python's Unicode regex behavior. Numeric replies and punctuation-only interventions are review candidates, not automatic corruption. A short speech such as `C'est un scandale !` must not be discarded just for being short.

URL detection uses `r"https?://|www\."`, case-insensitively. Keep URLs by default and flag incomplete addresses separately if encountered. Do not delete the entire speech or guess a broken URL. Any URL removal for a particular model must be a documented derived-text variant.

Supplied precomputed features still describe the original text. Do not claim they were recalculated after repairs. Newly fitted TF-IDF/embedding features should consistently use the chosen processed-text column.

## 5. Separate video notices and procedural speech

### Video-only placeholders

Create `is_video_placeholder` and an alias `is_placeholder` for this confirmed placeholder type. Use a **full-text match**, after whitespace normalization, to avoid excluding a substantive speech merely mentioning video:

```python
video_pattern = (
    r"intervention uniquement disponible en vid[eé]o\.?"
    r"(?: consulter la vid[eé]o en cliquant "
    r"(?:sur la miniature|ici))?\.?"
)
# normalized_text.str.fullmatch(video_pattern, case=False, na=False)
```

This covers the three observed forms: the short notice, the suffix `Consulter la vidéo en cliquant sur la miniature`, and the suffix `Consulter la vidéo en cliquant ici`.

Exclude confirmed placeholders from substantive research and emotion-label generation. A video notice is unavailable speech, not measured neutral emotion. Keep all official test rows and IDs. If predictions are later required for such rows, use a separately documented fallback based on valid training labels; do not create fake labels or predictions during preprocessing.

### Procedural speech

Create `is_procedural` using high-precision, language-specific whole-utterance rules. Keep broader ambiguous matches in `is_procedural_candidate` rather than automatically excluding them. Include a rule identifier and inspect samples and flag rates for each parliament.

Useful confirmed seed examples:

- French: `Quel est l'avis du Gouvernement ?`, `Quel est l'avis de la commission ?`, and formal `La parole est à ...` handoffs.
- English: requests such as `Will the hon. Gentleman give way?` and `Will the Minister give way?`.
- Italian: `Chiedo di parlare.`, `Ne ha facolta.`, `Ne ha facoltà.`, `Concluda.`, `La invito a concludere.`.

Do not classify all short replies, all repeated texts, applause, disagreement, or political opinions as procedural. In particular, affirmative or emotional reactions such as `Très bien !` and `C'est vrai !` are not removed merely because they repeat.

The primary substantive research view excludes confirmed procedural speech. A sensitivity view retains it. Document that rule coverage is preliminary and language dependent; filtering accuracy must itself be reviewed for cross-parliament comparability.

## 6. Keep repetitions as observations; group them for validation

Create two deterministic keys from text, using a stable digest such as SHA-256 rather than Python's randomized `hash()`:

- `text_key`: NFC/whitespace-normalized, conservatively repaired text, preserving case, punctuation and accents. Useful for caching text-only labels or embeddings.
- `validation_group_key`: NFKC plus casefold and whitespace normalization of the repaired text, preserving punctuation and accents. Use only for grouping, never as a numeric predictor.

Also retain raw-text comparison keys if needed to reproduce the original exact and normalized overlap audit. Count `text_occurrence_count` within each `(dataset, source, text_key)` and record that definition. Counts are descriptive metadata, not automatic model features computed from held-out data.

Do not globally keep just one copy of repeated text. Different dates, speakers or interventions can share the same wording. Even `(source, date, text)` is not proof of duplicate ingestion without original intervention provenance. Remove confirmed ingestion duplicates only with logged evidence and retained record mapping.

For text-only scoring or embeddings, process each unique `text_key` once and map the result back to every original record. Preserve occurrence weights in research summaries. Do not merge different punctuation or context-dependent targets under an overly aggressive cache key.

## 7. Treat NRC coverage as measurement availability

Create `nrc_no_hits = (nrc_hit_count_log == 0)` and check its consistency with lexical coverage. No matched NRC words means the lexicon supplied no measurement, not that the speech has no emotion.

- Preserve all supplied raw features.
- Create observed-score analysis columns such as `nrc_V_observed` and `nrc_A_observed`, masking values with `NaN` **only where `nrc_no_hits` is true**.
- Preserve genuine `0.5` scores when matches exist. Never configure a global missing sentinel of `0.5`.
- For a numeric model matrix, mask unavailable `nrc_V_*`, `nrc_A_*` and `nrc_D_*` score/dispersion features in a derived copy. Keep `nrc_hit_count_log` and `nrc_word_coverage` as coverage information. Inspect dictionary fallbacks for other NRC-derived context features rather than blindly replacing all zeros.
- Report coverage and no-match rates by parliament, year and topic alongside observed-score means. Exclude unavailable measurements from those means; do not average imputed values as observed emotion.

Model-specific handling:

| Downstream method | Treatment |
| --- | --- |
| Self-supervised learning on speech text | Keep valid speech text; NRC availability is not a prerequisite |
| Self-supervised numeric reconstruction | Supply an observation mask and implementation-supported input replacement; exclude originally unavailable values from reconstruction targets/loss |
| Tree-based XGBoost | Native `NaN` handling is available; retain a coverage indicator if useful, and use the same transformation for train/test |
| Algorithms requiring complete numeric inputs | Use an explicit training-fold-fitted imputer and retain missingness metadata; review whether missingness itself drives clusters |

Do not remove whole speeches solely for missing NRC evidence. XGBoost still requires valid target labels; self-supervision alone does not provide calibrated Valence/Arousal. Label construction is a separate, documented stage, and copying an input NRC score into a target is not independent validation of emotionality.

## 8. Exclude unsupported Italian features from the first shared feature set

These five supplied features were all zero throughout Italy:

```python
italy_unsupported_features = [
    "interruption_cue_present",
    "native_uncertainty_density",
    "native_applause_cue",
    "native_laughter_cue",
    "native_interruption_cue",
]
```

Their documented vocabularies are English/French. Italian texts contain relevant words despite the zero features: 44799 records matched `applauso`/`applausi` in an exploratory check. This is evidence of extraction/coverage failure; lexical matches alone are not validated counts of actual chamber events.

- Keep the Italian records and raw feature values for provenance.
- For the first pooled Comparing Parliaments numeric representation, exclude these five columns **for every parliament**, leaving 209 supplied numeric features in this release before further justified selection.
- For Italian-only numeric modelling, exclude these constant columns.
- Do not fill them with other countries' averages, or compare Italy's supplied zeros against other countries' event rates.
- A leaderboard model involving only the original French/UK/US train/test data may use a separate validated feature list; do not force its features to match an Italy comparison that serves another purpose.
- Rebuilding these concepts requires language-aware, comparable extraction definitions and manual validation. Do not silently patch only Italy with a new scale and present it as the same old feature.
- Audit other `native_*` features for language coverage too; nonzero values do not establish cross-language validity. The 209-column baseline is not a guarantee that all remaining measures are comparable.

## 9. Check unprovided features and fit learned transforms correctly

The dictionary lists 128 columns absent from these CSVs: 64 `tfidf_svd_*` and 64 `char_tfidf_svd_*`. They are unprovided representations, not empty cells in existing columns. Do not fabricate or zero-fill them. Generate them only if the selected workflow needs them.

After selecting eligible training records, split local training/validation **by `validation_group_key`**. Default to `GroupShuffleSplit` with `test_size=0.2` and `random_state=42`; this reserves approximately 20% of groups, not necessarily 20% of rows. Save record IDs/keys for each fold, not fragile positional arrays later applied to a differently filtered frame.

Fit vocabularies, TF-IDF, SVD/PCA, imputers, scalers and other learned transforms only on the training fold, then transform validation and test. Do not assume that unlabeled official test data may be used for self-supervised fitting; that is a separate competition-rule decision. Use one documented numeric scaling convention across parliaments when needed; per-parliament standardization of emotion scores would erase the differences being studied.

Report original and processed train/test overlaps with actual string examples. Do not delete the 826 normalized matches from the official test set. Assert that local training and validation share no validation groups. Recheck validation balance by source and year; text grouping alone does not ensure balance or establish generalization to another parliament or period.

Select model features explicitly. Exclude IDs, raw row positions, hashes, raw strings and flags used solely for auditing. Do not automatically insert parliament labels or year into the emotional representation used to compare those same categories. Any model-specific use of contextual predictors must be declared and evaluated separately.

## 10. Produce separate views and a reviewable handoff

Use stable, descriptive paths under a separate output directory, for example `processed/` and `reports/preprocessing/`. Prefer Parquet for full derived tables and CSV/JSON/Markdown for compact audits. Do not require a particular notebook or the previous agent's helper code.

Deliver:

1. **Full processed tables, per input dataset.** Preserve every row, original official ID/order, raw date/text/features, derived fields and provenance. Supply the official-test feature path with all original rows intact.
2. **`analysis_v1_2008_2019` views, per dataset/source.** Include valid dates in the agreed window, nonblank speech text, no video placeholders, and no confirmed procedural speech. Preserve repetition counts; no-letter/URL flags alone do not trigger removal.
3. **Procedural sensitivity views.** Same date window and placeholder rules, but retain procedural speech. For NRC-based summaries, use observed measurements and report denominators.
4. **Quarantine/review tables.** Missing/invalid dates, video placeholders, procedural candidates, encoding edits/unresolved candidates, and other text flags. Retain identities, reasons and original values. Quarantine means excluded from a named view, not deleted from the corpus.
5. **Feature manifest.** State available/unprovided features, the five exclusions for the common comparison, NRC masks, any fitted transform artifacts, counting conventions, and which metadata/flags are not predictors.
6. **Validation manifest.** Save selected training/validation record keys, grouping method, seed, overlap counts and source/year distributions. Feature-fitting data must match these folds.
7. **Audit summary and runnable entrypoint.** Record input hashes, configuration, software versions, per-source/year row counts and flag rates, each view's inclusion/exclusion counts, before/after examples, and a rerunnable command. Keep future preprocessing changes versioned by configuration/rule changes.

Records may have several flags. Report individual reason counts and the count of the union of exclusions; do not sum overlapping flags and present that as the number removed. If building a pooled research view from several supplied corpora, retain `dataset` and `source`, avoid appending sample/template files, and report contributions by original dataset. That research pooling must not become fitting on official test data for the prediction model.

## Completion checks

- Raw file hashes are unchanged. Full derived row counts match their inputs; official test IDs and order exactly match both the original test input and prediction template.
- Every analysis-v1 date satisfies `2008-01-01 <= date_parsed < 2020-01-01`. Missing/invalid dates never enter temporal views, and no date was invented.
- Primary views contain no confirmed placeholders or procedural speech; sensitivity views retain procedural speech. Neither view discards legitimate repeats just for repeating.
- Confirmed repairs have before/after evidence, preserve valid multilingual text, and are idempotent. Unknown encoding candidates remain flagged.
- NRC fallback masking uses match evidence, preserves observed `0.5`, and produces no fabricated emotion observations.
- The five unsupported Italian columns are absent from the shared model feature list for all countries. Unprovided SVD columns were not zero-filled.
- Train/validation groups are disjoint; learned preprocessors were fitted on their training fold. Official test records remain complete.
- All flagged/excluded records are traceable. State remaining measurement limitations, especially language coverage, procedural-rule coverage, speech-length differences, and sampling imbalance within the common date window.

In the final handoff, link the runnable entrypoint, configuration, processed views, feature/validation manifests and audit. Summarize observed counts and unresolved issues. Do not describe self-generated scores, imputed features or fallback predictions as ground truth.
