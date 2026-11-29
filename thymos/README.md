# Thymos

Thymos is a foresight prototype built around a CAPS-inspired use case: compare emotional tension in five parliamentary chambers, explore themes and groups, keep conditional scenario hypotheses, and assemble a decision note. It demonstrates an analyst's workflow; it is not an operational service of the French foreign ministry.

**The app's competition-data exports stay private.** The app's data files (`app/data.js`, `app/replay.js`, `app/groups.js`) are built locally and are git-ignored. The public Pages deployment never reads or copies them.

## Public app

[Open Thymos on GitHub Pages](https://liustone921.github.io/Democracy-AI/).

The deployed interface shows our real aggregate results: `scripts/build_public_site.py` computes every model figure from the tables in `results/` (see `results/README.md`). Example quotes, hemicycle seats, the replay's dots, the 2027 scenarios and the decisions are illustrative and labelled so. Interactions are simulations, nothing is sent to an institution, and state disappears on reload. Live speech scoring requires a local Python service and is unavailable on GitHub Pages.

Preview a public release from the repository root:

```powershell
python -B thymos/scripts/build_public_site.py --output ..\thymos-public-preview
python -m http.server 8000 --directory ..\thymos-public-preview
```

Open `http://localhost:8000`. Choose a new output directory each time; the builder refuses to overwrite an existing directory or write inside the repository.

The [GitHub Actions workflow](../.github/workflows/pages.yml) automatically publishes changes to the app, release scripts or public tests on `main`. It stages an explicit asset list and excludes research exports, Python scripts, model artifacts, PDFs and the preserved EDA report. The local research app below keeps its original data and scoring behavior.

| Folder | What it holds |
| --- | --- |
| `app/` | Thymos interface, logos and private data/scoring builders; public-only style and runtime adaptation |
| `results/` | aggregate result tables the public site is built from |
| `scripts/` | public release builder and JavaScript validation, using only Python/Node standard libraries |
| `tests/` | public/private deployment-boundary checks, run by GitHub Actions |
| `cas-usage/` | The use case as a one-page use case overview (`fiche-cas-usage.html`), the validated brief (`CAS-USAGE.md`) and the screen spec (`ECRANS.md`: one question, one visual answer, one decision per screen). |
| `analyses/` | The analyses behind the figures: trends, parties and opposition effect, foresight tests, government falls, bond spreads, bill fate, decision cases, forward tests. |
| `modele/` | Model components and their offline evaluation (`build.py`, `evaluate.py`, `diagnostics.py`, `audit.py`), and the human rating page template. |
| `ontologie/` | The ontology (`ontologie.json`), its transforms, and the analyst's questions used to evaluate it. |

## Run the research app locally

1. Put the competition files and the `eda-v2/cache` parquet files on your machine (never in this repository).
2. From `thymos/`, build the data: `python app/build_data.py`, `python app/make_replay.py`, `python app/make_groups.py`. The scripts currently contain the original author's absolute paths; configure those paths for your machine first.
3. Optional, for « Coller un texte »: `python app/score_server.py` (listens on 127.0.0.1:8777).
4. Open `app/app.html` in a browser.

Hemicycle photo: « Panorama de l'hémicycle de l'assemblée nationale », Richard Ying and Tangui Morlier, CC BY-SA 3.0, Wikimedia Commons.
