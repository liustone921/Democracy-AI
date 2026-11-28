# Beyond Congress: study protocol, version 0.2

The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center

## Public release boundary

This is an experimental, educational interface prototype. All interactive scores, counts and profile positions are invented.
They are not results from competition records, model predictions, fitted clusters or assessments of people or institutions.
The website includes no real speech excerpts, individual identifiers, test targets, trained weights or competition files.
There is no data-import facility. Download buttons export only the bundled synthetic demo and label it as such.

The team's real analysis stays outside this public release. Publishing real records or derived results requires
checking the applicable source licences and organiser instructions, seeking clarification when needed.
Numerical aggregation alone does not establish permission to publish. See privacy.md for the publication policy.

## Research question

Do similar emotional dynamics emerge across democratic and institutional contexts?
The project extends the comparative research question raised in *Emotions and Policy Views*:
https://socialeconomicslab.org/wp-content/uploads/2025/07/emotions.pdf

## Scope

- Main track: Comparing Parliaments. Supporting tracks: Emotion Beyond Topics; Robust and Explainable Emotionality.
- First window: 2008-01-01 <= parsed date < 2020-01-01.
- Corpora: Assemblée nationale, Sénat, Camera dei deputati, House of Commons and the US Congress corpus.
- Planned research rows: fit and time holdout; no official-test text or dev examples displayed publicly.
- This version is an interface prototype. All interactive numerical data and profile positions are synthetic.

## Measurements and selection

Keep valence, arousal and a negative/high-arousal proxy separate. A proxy is not a validated anger probability.
No NRC hits means measurement unavailable, even when the supplied fallback is 0.5. Keep genuine measured 0.5 scores.
Preserve raw rows and identifiers. Do not guess missing dates or globally deduplicate repeated interventions.
Compare only features with established cross-corpus availability using the same measurement scale.
Document language, translation, lexical coverage, transcription breaks, text length and procedural-speech effects.
Report all measured speech and substantive/other selection variants explicitly; those variants measure different populations.

## Unsupervised component

Learn transformations and clustering on fit only. Evaluate stability and temporal transfer, then interpret clusters internally with examples from fit.
Article 7 prohibits pretrained models for the data-science component. Any self-supervised encoder must start without pretrained weights.
Cluster IDs are pseudo-labels, not ground-truth emotions. The prototype profile explorer has no fitted model or real assignments.

## Synthetic fixture format

The bundled generator defines an immutable BC_DEMO_DATA object: version=1, status="demo", synthetic=true,
period={"start":2008,"end":2019}, provenance and rows. Its normalised SHA-256 is pinned in the publication configuration.
All row counts and measurements described below are invented interface examples.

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

There is no importer. Downloads carry synthetic-demo status. No uncertainty intervals are invented.
A future scientific release needs reviewed uncertainty and cluster outputs plus permission to publish them.

## Competition conditions to verify outside this interface

- Article 7 bis restricts dataset use, redistribution and retention, subject to applicable source licences.
- Article 13 sets confidentiality obligations, including a five-year commitment and end-of-contest return/destruction instructions.
- Do not reidentify people, perform unauthorised personal-data enrichment or reconstruct reserved test data or targets.
- Do not make named attributions of intentions, opinions or behaviours based solely on a model, or present results as judgments of people.
- Article 7 ter permits generative-AI tools and APIs only under its free-offer or organiser-provided-tool conditions;
  paid services/personal credits, personal GPUs, scraping and prohibited AutoML tools must not be used as described in that article.
- The team must verify its actual accounts and resources. This website cannot establish their billing or authorisation status.

## Interpretation limits

Cross-parliament differences are descriptive. Institutional composition, topics, speaker changes, translation and transcription practices can affect them.
Parliamentary text alone does not establish a speaker's internal state, emotional contagion between countries or effects on citizens' policy preferences.

## Next release

Establish permission before publishing real data or derived outputs. Review 2008-2019 preprocessing exports, cohort sizes and topic coverage,
add uncertainty estimated at an appropriate dependence level, and evaluate cluster stability. Publish only outputs permitted by the applicable licences and organiser instructions.

## Software licence

LICENSE.txt provides an MIT licence for this web software and its accompanying web documentation.
It does not license the competition dataset, external publications, lexicons or the retained legacy EDA report.
