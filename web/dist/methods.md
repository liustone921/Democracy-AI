# Beyond Congress: study protocol, version 0.1

## Research question

Do similar emotional dynamics emerge across democratic and institutional contexts?
The project extends the comparative research question raised in *Emotions and Policy Views*:
https://socialeconomicslab.org/wp-content/uploads/2025/07/emotions.pdf

## Scope

- Main track: Comparing Parliaments. Supporting tracks: Emotion Beyond Topics; Robust and Explainable Emotionality.
- First window: 2008-01-01 <= parsed date < 2020-01-01.
- Corpora: Assemblée nationale, Sénat, Camera dei deputati, House of Commons and the US Congress corpus.
- Research rows: fit and time holdout; no official-test text or dev examples in the platform.
- This version is an interface prototype. All interactive numerical data and profile positions are synthetic.

## Measurements and selection

Keep valence, arousal and a negative/high-arousal proxy separate. A proxy is not a validated anger probability.
No NRC hits means measurement unavailable, even when the supplied fallback is 0.5. Keep genuine measured 0.5 scores.
Preserve raw rows and identifiers. Do not guess missing dates or globally deduplicate repeated interventions.
Use the shared feature set for the cross-parliament representation; exclude the five unsupported Italian features from every corpus.
Document language, translation, lexical coverage, transcription breaks, text length and procedural-speech effects.
Report all measured speech and substantive/other selection variants explicitly; those variants measure different populations.

## Unsupervised component

Learn transformations and clustering on fit only. Evaluate stability and temporal transfer, then interpret clusters with examples from fit.
Cluster IDs are pseudo-labels, not ground-truth emotions. The prototype profile explorer has no fitted model or real assignments.

## Aggregate data contract (JSON, version 1)

Top-level keys: version=1; status="demo" or "research"; period={"start":2008,"end":2019}; provenance (nonempty string); rows (array).

Each row is one distinct stratum:

- source: assemblee | senat | italia | uk_commons | us_congress
- year: integer, 2008 through 2019
- topic: economy | finance | social | immigration | europe | climate | health | institutions | defense | digital
- procedural: boolean (chair or formula intervention)
- length: short (at most 10 words) | long (more than 10 words)
- n: non-negative speech count
- measured: non-negative measured-speech count, no greater than n
- valence, arousal, negative: observed means in [0,1], or null when measured=0

Scores must be means over the same measured-speech population within a stratum. The interface pools them by measured count, not by averaging cell means equally.
Assign each speech one primary topic when making additive strata. Exporting overlapping topic labels as separate strata would count speeches more than once.
Unknown and untagged themes are not currently represented: report their excluded count and the classification coverage in provenance. Do not silently equate the ten-topic subset with the entire corpus.

The importer checks schema, bounds, years, counts and duplicate strata. These mechanical checks do not independently validate scientific provenance.
Imported data stays in browser memory; reloading the page restores the bundled demo. Downloads carry dataset status.
No uncertainty intervals are invented; reviewed interval and cluster outputs need a dedicated extension of this contract before a scientific release.

## Interpretation limits

Cross-parliament differences are descriptive. Institutional composition, topics, speaker changes, translation and transcription practices can affect them.
Parliamentary text alone does not establish a speaker's internal state, emotional contagion between countries or effects on citizens' policy preferences.

## Next release

Connect reviewed 2008-2019 preprocessing exports, document cohort sizes and topic coverage, add uncertainty estimated at an appropriate dependence level,
load fitted cluster results and stability checks, and publish the scientific paper and White Book when produced.
