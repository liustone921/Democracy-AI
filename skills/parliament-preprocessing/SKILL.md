---
name: parliament-preprocessing
description: Preprocess the Hi!ckathon 2026 parliamentary speech datasets for Comparing Parliaments, with supporting topic and robustness analysis. Use for raw-data audits, conservative text preparation, speaker prefixes and stage directions, the validated procedural-turn detector, transcription breaks, analysis views, feature eligibility, splits and data discipline, while preserving prediction IDs.
---

# Parliamentary speech preprocessing

Produce reproducible preprocessing code, processed data, and an audit for the team's project: main Track 2, Comparing Parliaments; supporting Tracks 1 and 3. This skill is a standalone handoff. Do not depend on the original conversation, another agent's temporary files, or an existing notebook. The runnable pipeline ships beside this file: `notebook/01_clean_data.ipynb` and its library `notebook/lib/` (identity, dates, text rules, splits, masks, views, objects), and the validated procedural rules in `scripts/procedural/`. Set `HICKATHON_DATA` to the folder holding the competition files (default `~/Downloads/hackathon`, only read), `HICKATHON_DB` to write the database elsewhere than `$HICKATHON_DATA/clean.duckdb`, and `HICKATHON_WORK` for the 12 work files the notebook builds when they are missing or were built from other inputs or rules: Parquet copies of the three CSVs, the split files, the procedural flags (default `~/.cache/hickathon`, never the data folder unless it points there). `notebook/lib/config.py` reads all three; `notebook/requirements.txt` pins the packages (Python 3.11 to 3.14).

## Agreed defaults

- Use **2008-01-01 through 2019-12-31 inclusive** for the first Comparing Parliaments analysis. Implement the upper boundary as `date_parsed < 2020-01-01`. A study of later years (2020 to 2024) is a separate, named, dated view built under the same rules.
- Preserve all raw files. Write derived outputs to a separate directory. Retain original text, original dates, record identity, and exclusion reasons.
- Separate research views from prediction data. Never remove or reorder official test IDs in the full processed test table.
- Do not globally deduplicate speeches, guess dates, interpret unavailable NRC scores as neutral, or interpret unsupported Italian features as true zeros.
- Implement these defaults without requesting routine decisions again. Report genuine input/schema problems; do not silently invent replacements.
- This is preprocessing, not permission to generate arbitrary emotion labels, train a final model, transcribe external videos, or publish data.

### Data discipline

| Data | Research views (descriptive) | Models |
| --- | --- | --- |
| `fit` | read | train, explore, fit every learned transform |
| `holdout_time` | read: its supplied features describe later years | read once, at the end, to evaluate |
| `dev` | not read | select models on `dev_unseen`, sparingly |
| Official test (`x_test_final`) | never read | only predicted; never explored, sampled, labelled or used to tune rules |
| Italy | `italia_fit` and `italia_holdout_time` | same roles as the train splits |

Statistics computed on holdout rows never feed a model decision (features, hyperparameters, labels, rule tuning). Samples drawn to build or validate rules come from `fit` only.

## 1. Discover inputs and establish identity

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
- Original `id`, where supplied. Do not manufacture an official Italian ID. A clearly named derived Italian record key is sufficient (`italia-<row_index_raw>`).
- For Italy, add the derived source label `italia`; preserve existing source labels elsewhere: `assemblee`, `senat`, `uk_commons`, `us_congress`.
- A table row including the header is `row_index_raw + 2`. Physical CSV line numbers can differ when fields contain newlines; use a CSV parser's physical line positions if reporting editor line numbers.
- The official `id` encodes chamber and date: it is identity, never a predictor.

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
| Video-only notices, long form | 1791 | 7 | 0 |
| Video-only notices, short parenthesized form | 1545 | about 0 | 0 |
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
in_analysis_window = date_parsed.ge("2008-01-01") & date_parsed.lt("2020-01-01")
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

Flag additional encoding candidates with a conservative pattern such as `r"Ã.|Â[\s ]|â[€™œ]"`, replacement characters, or invalid control characters. Review their contexts; do not apply blanket Latin-1/UTF-8 recoding to otherwise valid multilingual text. Log each changed record with its raw text, processed text, rule and identity. The reference release had 21 confirmed repaired records in total.

Add quality metadata:

- `is_blank`, `has_no_letters`, `has_url`, `mojibake_candidate`, `mojibake_repaired`, `unresolved_mojibake`.
- `has_replacement_character`, `has_control_character` excluding normal tabs/newlines.
- Character and whitespace-word counts, including flags for at most 3 and at most 5 words. Name the counting convention; these counts need not equal the original tokenizer-based feature counts.

The no-letter check used in the audit is absence of `r"[^\W\d_]"` under Python's Unicode regex behavior. Numeric replies and punctuation-only interventions are review candidates, not automatic corruption. A short speech such as `C'est un scandale !` must not be discarded just for being short.

URL detection uses `r"https?://|www\."`, case-insensitively. Keep URLs by default and flag incomplete addresses separately if encountered. Do not delete the entire speech or guess a broken URL. Any URL removal for a particular model must be a documented derived-text variant.

Supplied precomputed features still describe the original text. Do not claim they were recalculated after repairs. Newly fitted TF-IDF/embedding features should consistently use the chosen processed-text column. `notebook/lib/text_rules.py` holds these repairs, flags and keys.

### Video-only placeholders

Create `is_video_placeholder` and an alias `is_placeholder`. Use a **full-text match**, after whitespace normalization, to avoid excluding a substantive speech merely mentioning video:

```python
video_pattern = (
    r"intervention uniquement disponible en vid[eé]o\.?"
    r"(?: consulter la vid[eé]o en cliquant "
    r"(?:sur la miniature|ici))?\.?"
)
video_paren_pattern = r"\(disponible uniquement en vid[eé]o\)"
# normalized_text.str.fullmatch(video_pattern, case=False, na=False)
# | normalized_text.str.fullmatch(video_paren_pattern, case=False, na=False)
```

This covers the four observed forms: the short notice, its two suffixes (`Consulter la vidéo en cliquant sur la miniature`, `... ici`), and the parenthesized `(disponible uniquement en vidéo)`, which the official test almost never contains.

Exclude confirmed placeholders from substantive research and emotion-label generation. A video notice is unavailable speech, not measured neutral emotion. Keep all official test rows and IDs. If predictions are later required for such rows, use a separately documented fallback based on valid training labels; do not create fake labels or predictions during preprocessing.

## 5. Separate what was not said: speaker prefixes and stage directions

`text_spoken` is the text a member actually said. Build it from `text_for_model` by cutting the speaker prefix and the stage directions, and keep both as evidence columns. Keep both texts in every model view, because the two tasks need different inputs:

- **Research (comparing parliaments):** read `text_spoken`. It measures the members, not the stenographer, and it does not jump at a transcription break.
- **Prediction (the leaderboard):** the goal is to reproduce the organizers' scorer, which most likely read the transcript as supplied, stage directions included. Compare `text_for_model` (raw, repaired), `text_spoken`, and `text_spoken` with the stage directions as a separate segment, and keep the one that validates best. A transcription break does not hurt here, since the official test is a random draw of the same chamber-years. Patterns are in `notebook/lib/text_rules.py` (`PREFIX`, `PASSAGE`, `MARKERS`).

- **US speaker prefix:** nearly every Congress text opens with the speaker, for example `Mr. BOEHNER.`. Extract it as `speaker_prefix`, with `is_presiding_officer` when it names the chair. No row of this release opens with a presiding-officer title: the chair's turns were removed upstream. The prefix is a usable speaker identifier; it is never part of the spoken text.
- **Italian prefix:** from April 2018, about 35 % of Italian texts open with the speaker's role, name or group in parentheses (`(FDI).`). Treat it like the US prefix.
- **Stage directions:** passages of at most 400 characters in parentheses (French and Italian records) or square brackets (anywhere). Classify each passage by marker type:
  - applause;
  - protests;
  - exclamations;
  - laughter;
  - interruption;
  - suspension;
  - other reaction;
  - procedure (votes, sitting notes).

  Keep a row whose only content is a stage direction as `stage_only`. In the Sénat, parentheses mostly carry legislative text (`(Non modifié)`, `(Supprimé)`); in the Commons they carry constituencies. Neither is a stage direction.
- **Reference counts:** 137,647 stage directions. Assemblée reactions fall from 5 to 7.5 % of rows (2007-2012) to under 0.4 % from 2014. The Sénat, Commons and Congress carry almost none.

## 6. Classify procedural turns with the validated detector

`scripts/procedural/rules.py` exposes `classify(text, source)`. It returns the category, the rule id, a `candidate` flag, the speaker prefix and the stage directions. The rule tables are in `ruleset/`, one module per language, each rule typed (`Rule`, `Lead`: id, kind, scope, pattern).

The detector reads the spoken words, normalized (NFKC, casefold, one space). A lead rule decides a row that opens on an unambiguous chair formula (`La parole est à`, `Je mets aux voix`, `Ne ha facoltà`, `Order.`), within a length limit. Otherwise the row is a chain of pieces, each fully matching one rule of its chamber. One unmatched piece makes the row substantive: precision is chosen over recall. A chair verb decides only with a procedural object (`je suis saisi d'un amendement`, `nous en venons aux questions`, `prendo atto che...`), so « Je suis saisi d'indignation » or « nous en sommes à 1,7 % » stays substantive.

| Category | What it holds |
| --- | --- |
| `chair_procedural` | Whoever runs the sitting: giving the floor, opening, suspending, votes and results, order of business, time and order calls, quorum, procedural motions. A member's floor management too: `Je demande la parole`, `Will the hon. Gentleman give way?`, `I yield to the gentleman from...` |
| `formula_opinion` | Content-free formulaic answers and the question that calls them: `Quel est l'avis de la commission ?`, `Même avis.`, `Il est défendu.`, `Parere contrario`, `I beg to move...` |
| `reaction` | Interjections: `Très bien !`, `Hear, hear.`, `Vergogna!`. Emotional content; never removed from emotion analysis |
| `substantive` | Everything else. `candidate` marks ambiguous rows (`Oui.`, `Merci.`, `I thank the Senator.`) without changing the category |
| `placeholder` | Video-only notices: unavailable speech, not neutral speech |

Two boundaries were decided:
- The PMQs ritual question (`if he will list his official engagements`) and its stock answer are `formula_opinion`.
- In Congress, a bill or amendment offered by formula is `formula_opinion`; a motion (cloture, recommit, adjourn) is `chair_procedural`.

### Validation and known limits

- **Protocol:** one fresh sample per chamber after the rules were frozen, 400 rows:
  - 200 flagged rows, stratified by category (at least 30 per category);
  - 200 unflagged rows, 40 per length bin (1-3, 4-8, 9-20, 21-60, more than 60 words);
  - each row weighted by its stratum's population;
  - labelled blind by an LLM that never saw the rules' decision;
  - every disagreement read by a person, whose reading wins.

  Draw the next round from `fit` only.

| Chamber | Chair precision | Chair recall | Formula precision | Reaction recall |
| --- | ---: | ---: | ---: | ---: |
| Assemblée | 1.000 | 0.85 | 1.000 | 0.92 |
| Sénat | 1.000 | 0.90 | 1.000 | 0.92 |
| Commons | 1.000 | 0.62 | 0.967 | 0.17 |
| Congress | 1.000 | 0.76 | 0.967 | none present |
| Camera | 1.000 | 0.74 | 1.000 | 0.53 |

- **Chair and formula flags** are reliable in all five chambers; their 95 % lower bounds on chair precision are 0.958 to 0.979.
- **Reaction shares are not comparable across chambers.** Hansard prints Commons heckles as short lines without exclamation marks, so the detector finds only 17 % of them.
- **Shares of rows:** chair plus formula turns are 27.8 % of rows in the Assemblée, 44.0 % in the Sénat, 46.2 % in the Camera, 37.2 % in Congress and 6.5 % in the Commons, but only 1 to 19 % of words. The Sénat's share rises from about 37 % (2007) to over 50 % (from 2020): track it as a measure of its own.
- **Do not use the older detectors:**
  - The broad keyword regex flagged 35 % of Assemblée rows and 47 % of Sénat rows, and only 39 % and 55 % of those flags were procedure.
  - The short seed lists miss 22 to 53 % of procedure.

### Using the categories without biasing emotion

Removing neutral turns changes what a mean measures. On train rows minus dev, Assemblée against Sénat before June 2022, anger (`ctx_negative_high_arousal_fraction`, in points):

| Variant | Sénat level | Gap |
| --- | ---: | ---: |
| All rows | 1.37 | +0.74 |
| All rows, word-weighted | 1.96 | +0.36 |
| Without chair and formula turns | 2.18 | +0.39 |
| Substantive only | 2.04 | +0.25 |

- **Levels:** a statement about how angry a chamber is uses all rows, row- or word-weighted. Dropping neutral turns inflates levels: the Sénat gains 59 % above.
- **Comparisons:** report all rows word-weighted, substantive only, and the split of the gap into composition (shares of turn types) and within-type parts. Never report the filtered gap alone.
- **Research views:** `analysis_v1` excludes chair and formula turns. The sensitivity view keeps them. Both carry the category column.
- **Models:** keep every row, because the official test contains chair and formula turns. The category and `candidate` are input columns, never a filter.

## 7. Detect transcription breaks from the data

Conventions change inside one chamber's record; a measure built on stage cues or punctuation then changes without any change in behaviour. Detect breaks rather than hard-coding dates. `notebook/lib/breaks.py` does this:
- the series are monthly marker counts per chamber and marker type;
- binary segmentation keeps a split where a two-rate Poisson model beats one rate by 50 in log-likelihood, with at least 6 months on each side, rates at least 3 times apart and 30 markers on the higher side.

Write `record_break` (one row per break) and `record_style_period` (the periods between breaks).

| Chamber | Detected breaks (this release) |
| --- | --- |
| Assemblée | May-July 2013 (applause, exclamations, protests, laughter, suspension, procedure markers fall to near zero; applause divided by about 140); March 2017 (procedure); March 2020 (laughter) |
| Camera | October 2006 and August 2013 (protests); April 2018 (speaker prefixes appear) |
| Congress | June 2007 and March 2014 (`revise and extend` notes fall) |

These breaks are computed on research rows (train minus dev); the dates move slightly with the rows read.

A break does not establish its cause. Never compare stage-cue features across a break; give models and comparisons the style period as a control.

## 8. Keep repetitions as observations; group them for validation

Create two deterministic keys from text, using a stable digest such as SHA-256 rather than Python's randomized `hash()`:

- `text_key`: NFC/whitespace-normalized, conservatively repaired text, preserving case, punctuation and accents. Useful for caching text-only labels or embeddings.
- `validation_group_key`: NFKC plus casefold and whitespace normalization of the repaired text, preserving punctuation and accents. Use only for grouping, never as a numeric predictor.

Also retain raw-text comparison keys if needed to reproduce the original exact and normalized overlap audit. Count `text_occurrence_count` within each `(dataset, source, text_key)` and record that definition. Counts are descriptive metadata, not automatic model features computed from held-out data.

Do not globally keep just one copy of repeated text. Different dates, speakers or interventions can share the same wording. Even `(source, date, text)` is not proof of duplicate ingestion without original intervention provenance. Remove confirmed ingestion duplicates only with logged evidence and retained record mapping.

For text-only scoring or embeddings, process each unique `text_key` once and map the result back to every original record. Preserve occurrence weights in research summaries. Do not merge different punctuation or context-dependent targets under an overly aggressive cache key.

## 9. Treat NRC coverage as measurement availability

Create `nrc_no_hits = (nrc_hit_count_log == 0)` and check its consistency with lexical coverage. No matched NRC words means the lexicon supplied no measurement, not that the speech has no emotion.

- Preserve all supplied raw features.
- Create observed-score analysis columns such as `nrc_V_observed` and `nrc_A_observed`, masking values with `NaN` **only where `nrc_no_hits` is true**.
- Preserve genuine `0.5` scores when matches exist (8,270 train and test rows in this release). Never configure a global missing sentinel of `0.5`.
- For a numeric model matrix, mask unavailable `nrc_V_*`, `nrc_A_*` and `nrc_D_*` score/dispersion features in a derived copy. Keep `nrc_hit_count_log` and `nrc_word_coverage` as coverage information.
- Report coverage and no-match rates by parliament, year and topic alongside observed-score means. Exclude unavailable measurements from those means; do not average imputed values as observed emotion.
- **Two pipelines:** NRC, `en_*` and `ctx_*` features are computed on an English machine translation for French and Italian rows, and on the original for English rows. A cross-language difference in these features compares pipelines as much as parliaments. The feature manifest records `computed_on` for each feature.
- **Translation artefacts in one-word formulas:** the formula `Défendu.` scores 100 % anger in `ctx_negative_high_arousal_fraction`, while `Il est défendu.` scores 0. These rows are a fraction of a percent, yet they move an all-rows gap between chambers by up to 0.4 point. Check the measures of the most frequent short formulas per chamber before comparing all-rows means.
- **Conditional fallbacks:** ten `ctx_*` features take the dictionary's fallback (0.5 or 0) even when NRC words match, whenever their condition holds. Flag them in the manifest (`conditional_fallback`); do not mask them silently.

  | Feature | Condition | Fallback |
  | --- | --- | ---: |
  | `ctx_arousal_mean_negative` | `nrc_V_fraction_below_040 = 0` | 0.5 |
  | `ctx_arousal_mean_positive` | `nrc_V_fraction_above_060 = 0` | 0.5 |
  | `ctx_valence_std_high_arousal` | `ctx_high_arousal_fraction = 0` | 0 |
  | `ctx_negation_scope_valence_mean`, `ctx_negation_scope_arousal_mean` | `ctx_negation_scope_hit_fraction = 0` | 0.5 |
  | `ctx_intensifier_scope_magnitude_mean` | `ctx_intensifier_scope_hit_fraction = 0` | 0 |
  | `ctx_before_exclamation_arousal_mean` | `en_exclamation_sentence_fraction = 0` | 0.5 |
  | `ctx_after_question_valence_mean` | `en_question_sentence_fraction = 0` | 0.5 |
  | `ctx_valence_abs_adjacent_change`, `ctx_arousal_abs_adjacent_change` | `nrc_hit_count_log < ln(3)` | 0 |

Model-specific handling:

| Downstream method | Treatment |
| --- | --- |
| Self-supervised learning on speech text | Keep valid speech text; NRC availability is not a prerequisite |
| Self-supervised numeric reconstruction | Supply an observation mask and implementation-supported input replacement; exclude originally unavailable values from reconstruction targets/loss |
| Tree-based XGBoost or LightGBM | Native `NaN` handling is available; retain a coverage indicator if useful, and use the same transformation for train/test |
| Algorithms requiring complete numeric inputs | Use an explicit training-fold-fitted imputer and retain missingness metadata; review whether missingness itself drives clusters |

Do not remove whole speeches solely for missing NRC evidence. A tree model still requires valid target labels; self-supervision alone does not provide calibrated Valence/Arousal. Label construction is a separate, documented stage, and copying an input NRC score into a target is not independent validation of emotionality. For any target built from NRC, the NRC and `ctx_*` families are leak-prone: flag them, and flag any feature correlated above 0.95 with the target.

## 10. Exclude unsupported Italian features from the first shared feature set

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
- Rebuilding these concepts requires language-aware, comparable extraction definitions and manual validation. Do not silently patch only Italy with a new scale and present it as the same old feature. The stage directions of section 5 are such a rebuild for French and Italian records.
- Audit other `native_*` features for language coverage too; nonzero values do not establish cross-language validity. The 209-column baseline is not a guarantee that all remaining measures are comparable.

## 11. Splits, unprovided features and learned transforms

The dictionary lists 128 columns absent from these CSVs: 64 `tfidf_svd_*` and 64 `char_tfidf_svd_*`. They are unprovided representations, not empty cells in existing columns. Do not fabricate or zero-fill them. Generate them only if the selected workflow needs them.

The team's splits of `x_train_final`, kept as id lists:

| Split | Rows | Definition |
| --- | ---: | --- |
| `holdout_time` | 70,192 | The latest period of each chamber: Assemblée and Congress from 2023-01-01, Sénat from 2024-01-01, Commons from 2018-01-01. Italy from 2021-01-01 (`italia_holdout_time`) |
| `dev` | 79,789 | A random 10 % of every remaining chamber-year: `hash(id \|\| 'hickathon7') % 10 = 0` in DuckDB; Italy, without ids, hashes `clean_text`, so every copy of a text shares a split. Same shape as the official test, a random 30 % of each chamber-year |
| `dev_unseen` | 63,189 | Dev rows whose `validation_group_key` never occurs in `fit`: the selection set |
| `fit` | 719,915 | The rest |

- **Why `dev_unseen`:** the official test shares no exact text with train, but 20.8 % of random dev rows have their exact text in `fit` (formulas, reactions, repeated announcements). Scores on the full dev flatter a model that memorizes text.
- **Why `holdout_time`:** the official test never tests a later period, so the time holdout is the only check of drift.
- **Cross-validation inside `fit`:** group folds by `validation_group_key`. Group by sitting (chamber and date) as well when a feature uses other speeches of the same sitting.
- Save record IDs/keys for each split and fold, not fragile positional arrays later applied to a differently filtered frame. Assert that groups never cross folds and that `dev_unseen` keys never occur in `fit`.

Fit vocabularies, TF-IDF, SVD/PCA, imputers, scalers and other learned transforms only on `fit` (or the training fold), then transform the other splits and the test. Do not assume that unlabeled official test data may be used for self-supervised fitting; that is a separate competition-rule decision. Use one documented numeric scaling convention across parliaments when needed; per-parliament standardization of emotion scores would erase the differences being studied.

Report original and processed train/test overlaps with actual string examples. Do not delete the 826 normalized matches from the official test set. Recheck balance by source and year; text grouping alone does not ensure balance or establish generalization to another parliament or period.

Select model features explicitly. Exclude IDs, raw row positions, hashes, raw strings and flags used solely for auditing. Do not automatically insert parliament labels or year into the emotional representation used to compare those same categories. Any model-specific use of contextual predictors must be declared and evaluated separately.

## 12. Derived objects

Build these reference objects from the cleaned tables; each keeps its keys and the rule that made it:

- **Sitting:** chamber and date, with the count of each turn type and stage-direction type. A sitting-level feature for one speech leaves that speech out.
- **Speaker:** from the US prefix (1,856 distinct speakers in this release), and from the Italian prefix where present. Speaker baselines are fitted on `fit` only, cross-fitted.
- **Theme:** the organizers' 10 themes, tagged by keywords from the multilingual dictionary on the spoken text, with matched-term counts (every occurrence, adjacent ones included) and the dictionary's ambiguity flags. No theme matched for 70 % (Commons) to 87 % (Camera) of speeches: report untagged shares and never treat them as a theme. Keep the many-to-many link `speech_theme`.
- **Record break and style period:** section 7.
- **Emotion gaps between chambers:** computed under the variants of section 6, never on the filtered rows alone, over the event periods and the analysis window, all named in `gap_period`. A contrast resting on one sitting day gets no interval, and `interval_note` says why.

A chamber's emotion score blends four effects: the chamber itself (its rules, its language, its stenographers), the period, the topic, and only then the speakers' tone. A gap in levels between two chambers therefore cannot be told apart from a gap in transcription. The firmest comparison reads reactions rather than levels: it takes the moments when every chamber treats the same topic at the same dates, so that only the institution differs, and compares differences of differences.

## 13. Produce separate views and a reviewable handoff

Write every derived output under one output directory of its own, apart from the raw files: full tables in Parquet or one DuckDB database, compact audits in CSV, JSON or Markdown. Do not require a particular notebook or the previous agent's helper code.

Deliver:

1. **Full processed tables, per input dataset.** Preserve every row, original official ID/order, raw date/text/features, derived fields, `text_spoken`, `speaker_prefix`, stage directions, procedural category, split and provenance. Supply the official-test feature path with all original rows intact.
2. **`analysis_v1_2008_2019` views, per dataset/source.** Research rows only (section "Data discipline"). Include valid dates in the agreed window, nonblank speech text, no video placeholders, no stage-only rows, and no chair or formula turns. Preserve repetition counts; no-letter/URL flags alone do not trigger removal.
3. **Procedural sensitivity views.** Same date window and placeholder rules, but retain chair and formula turns. For NRC-based summaries, use observed measurements and report denominators.
4. **Model views.** `model_fit`, `model_dev`, `model_dev_unseen` and `model_test` (official order), every row kept, with the model feature list.
5. **Quarantine/review tables.** Missing/invalid dates, video placeholders, stage-only rows, procedural candidates, encoding edits/unresolved candidates, and other text flags. Retain identities, reasons and original values. Quarantine means excluded from a named view, not deleted from the corpus.
6. **Feature manifest.** State available/unprovided features, `computed_on`, the five exclusions for the common comparison, NRC masks, conditional fallbacks, leak-prone families, any fitted transform artifacts, counting conventions, and which metadata/flags are not predictors.
7. **Validation manifest.** Save split and fold keys, grouping method, seed, overlap counts and source/year distributions. Feature-fitting data must match these folds.
8. **Audit summary and runnable entrypoint.** Record input hashes, configuration, software versions, per-source/year row counts and flag rates, each view's inclusion/exclusion counts, before/after examples, and a rerunnable command. Keep future preprocessing changes versioned by configuration/rule changes.

Records may have several flags. Report individual reason counts and the count of the union of exclusions; do not sum overlapping flags and present that as the number removed. If building a pooled research view from several supplied corpora, retain `dataset` and `source`, avoid appending sample/template files, and report contributions by original dataset.

## Completion checks

- Raw file hashes are unchanged. Full derived row counts match their inputs; official test IDs and order exactly match both the original test input and prediction template.
- No research view or rule sample read official test rows or dev rows; holdout rows were read by research views only. Model selection read `dev_unseen` only, a counted and logged dev-based decision. Official-test checks (schema, ID order, finite predictions) are a separate mechanical verification, never a model decision.
- Any model feature derived from transcription breaks uses breaks detected on `fit` rows only; breaks computed on research rows (fit plus holdout) serve description only.
- Every analysis-v1 date satisfies `2008-01-01 <= date_parsed < 2020-01-01`. Missing/invalid dates never enter temporal views, and no date was invented.
- Primary views contain no confirmed placeholders, stage-only rows, or chair and formula turns; sensitivity views retain chair and formula turns; model views retain every row. No view discards legitimate repeats just for repeating.
- Emotion levels are reported on all rows; chamber comparisons carry the all-rows word-weighted, substantive-only and composition/within variants.
- Speaker prefixes and stage directions are cut from `text_spoken` and kept as evidence; no comparison of stage-cue features crosses a detected break.
- Confirmed repairs have before/after evidence, preserve valid multilingual text, and are idempotent. Unknown encoding candidates remain flagged.
- NRC fallback masking uses match evidence, preserves observed `0.5`, flags conditional fallbacks, and produces no fabricated emotion observations.
- The five unsupported Italian columns are absent from the shared model feature list for all countries. Unprovided SVD columns were not zero-filled.
- Split and fold groups are disjoint; `dev_unseen` shares no group with `fit`; learned preprocessors were fitted on `fit`. Official test records remain complete.
- All flagged/excluded records are traceable. State remaining measurement limitations, especially language coverage, the two feature pipelines, procedural-rule recall, transcription breaks, speech-length differences, and sampling imbalance within the common date window.

In the final handoff, link the runnable entrypoint, configuration, processed views, feature/validation manifests and audit. Summarize observed counts and unresolved issues. Do not describe self-generated scores, imputed features or fallback predictions as ground truth.
