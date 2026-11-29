# Thymos

Thymos is the use case and the app built on our pipeline: the foresight team of the French foreign ministry (CAPS) measures and compares the emotional tension of parliamentary debates in five chambers, and decides which themes, signals and 2027 hypotheses to act on.

**No competition data is published here.** The contest rules (article 7 bis) and this repository's public status forbid it. Every file below is code or documentation. The app's data files (`app/data.js`, `app/replay.js`, `app/groups.js`) are built locally from the competition data and are git-ignored.

| Folder | What it holds |
| --- | --- |
| `cas-usage/` | The use case in Palantir's « use case overview » template (`fiche-cas-usage.html`), the validated brief (`CAS-USAGE.md`) and the screen spec (`ECRANS.md`: one question, one visual answer, one decision per screen). |
| `app/` | The Thymos prototype: `app.html` (decision-first screens), `kit.html` (style kit: Linear light measured, Monarch header), `score_server.py` (paste a text, get its scores), the data builders, `CAPABILITIES.md`, `DISTILLATION.md`, logos. |
| `analyses/` | The analyses behind the figures: trends, parties and opposition effect, foresight tests, government falls, bond spreads, bill fate, decision cases, forward tests. |
| `modele/` | Model components and their offline evaluation (`build.py`, `evaluate.py`, `diagnostics.py`, `audit.py`), and the human rating page template. |
| `ontologie/` | The ontology written from Palantir's documentation (`ontologie.json`), its transforms, and the analyst's questions used to evaluate it. |

## Run the app locally

1. Put the competition files and the `eda-v2/cache` parquet files on your machine (never in this repository).
2. Build the data: `python app/build_data.py`, `python app/make_replay.py`, `python app/make_groups.py` (paths at the top of each script).
3. Optional, for « Coller un texte »: `python app/score_server.py` (listens on 127.0.0.1:8777).
4. Open `app/app.html` in a browser.

Hemicycle photo: « Panorama de l'hémicycle de l'assemblée nationale », Richard Ying and Tangui Morlier, CC BY-SA 3.0, Wikimedia Commons.
