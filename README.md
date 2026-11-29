# Democracy-AI

> The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center

Built for Hi!ckathon #7 (Hi! PARIS, theme AI & Democracy; the organisers' repositories: https://github.com/hi-paris).

Democracy-AI predicts the valence and arousal of parliamentary speeches in French and English, from the Assemblée nationale, the Sénat, the House of Commons and the US Congress. Our best leaderboard model, `swap_bag`, scored 0.64 on valence and 0.71 on arousal. It blends twelve readers, each trained on public human ratings or on our own debates, then stacks a second valence term on that blend.

## Thymos web app

**[Open Thymos](https://liustone921.github.io/Democracy-AI/)** — an interactive parliamentary-debate dashboard built around a foresight analyst's workflow: compare trajectories, replay sessions, explore topics and groups, keep scenario hypotheses, and assemble a note.

The public GitHub Pages version uses **synthetic data only**. Every chart, quotation, seat allocation, agreement score and scenario is invented to demonstrate the interface. Decisions and notifications are simulated and last only until reload. No competition records or model weights are included in the deployed website.

GitHub Pages serves static files and cannot run the Python speech-scoring service. The public app explains how to run predictions locally; it does not upload speeches or present invented scores as model predictions. The research interface and its private data builders remain in [`thymos/`](thymos/README.md). Its five-chamber design includes Italy, while the shipped `affect` prediction model supports the four French/English sources described above.

The first Comparing Parliaments research window is **2008–2019**. Later regime illustrations and 2027 scenarios are separate views; the public versions remain synthetic, not research findings or forecasts.

### Preview and deploy

Build a public release into a new folder **outside the repository**, then serve that folder:

```powershell
python -B thymos/scripts/build_public_site.py --output ..\thymos-public-preview
python -m http.server 8000 --directory ..\thymos-public-preview
```

Open `http://localhost:8000`. No Python ML dependencies or npm install are needed for this public demo.

The [Pages workflow](.github/workflows/pages.yml) checks the publication boundary, generates the synthetic release, validates its JavaScript, and deploys only the staged assets. Push changes under `thymos/app/`, `thymos/scripts/` or `thymos/tests/` to `main`, or run **Actions → Deploy Thymos to GitHub Pages → Run workflow**. Repository **Settings → Pages → Source** must be **GitHub Actions**.

## Quickstart

With Python 3.11, from the repository root, on macOS or Linux:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python inference.py train.csv predictions.csv
```

On Windows, in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python inference.py train.csv predictions.csv
```

`inference.py` reads the first 10,000 rows of `train.csv`, a CSV in the official format, and writes `predictions.csv` with `id`, `valence_chunks_weighted_mean` and `arousal_chunks_weighted_mean`, each in [0, 1]. It needs no setting, because the trained model is committed in `artifacts/`. The run takes about 25 seconds on an M-series Mac with its GPU, and a few minutes on a laptop CPU. To score every row of a file, run `python -m affect.predict IN.csv OUT.csv`.

`inference.ipynb` runs the same preprocessing and inference step by step, each step explained, for the live code assessment: put `train.csv` beside it and run every cell.

The install is editable (`-e`) because the package imports the cleaning code from `skills/` and must run inside this repository.

## Repository

| Path | Holds |
| --- | --- |
| `inference.py` | the live exam's entry point |
| `inference.ipynb` | the same run step by step: read, clean, score each reader, blend and calibrate |
| `affect/` | the model package: its readers, the training steps and `predict` ([documentation](affect/README.md)) |
| `artifacts/` | the trained model |
| `skills/parliament-preprocessing/` | the cleaning pipeline: its rules (`SKILL.md`), the notebook that builds `clean.duckdb` from the competition files, the procedural-turn detector |
| `tests/` | the end-to-end test of `predict` |
| `docs/` | [scientific paper](docs/scientific_paper.pdf), [white book](docs/white_book.pdf), and the preserved `hickathon-eda.html` |
| `thymos/` | foresight use case, research interface, analyses, ontology and synthetic public deployment ([documentation](thymos/README.md)) |
| `.github/workflows/pages.yml` | checks and deploys the public Thymos app |

## Train

Training runs in two stages. The cleaning notebook builds `clean.duckdb` from the raw competition files, which it reads from `HICKATHON_DATA` (default `~/Downloads/hackathon`); raw competition files stay outside version control. `affect.train` then trains the components using that database, public rating sets and the frozen French pseudo labels committed with the model.

The method combines self-supervised pretraining, supervised learning from public human ratings, and pseudo-label training. It is not a purely unsupervised model. Exact historical regeneration is limited: the code that produced the frozen French pseudo labels is unavailable, calibration uses official test-input statistics, and stack weights use leaderboard feedback. See the [model documentation](affect/README.md) before treating leaderboard results as independent research validation.

```sh
python -m pip install -e ".[notebook]"
jupyter nbconvert --to notebook --execute skills/parliament-preprocessing/notebook/01_clean_data.ipynb
python -m affect.train all
```

The [training section](affect/README.md#train) of the package's documentation gives each step's inputs and duration. `python -m affect.datasets` fetches the public rating sets into `AFFECT_PUBLIC` and checks them ([data](affect/README.md#data)).

## Test

```sh
python -m pip install -e ".[dev]"
python -m pytest
ruff check . && ruff format --check .
```

The test runs `predict` on 2,000 official test rows, 500 per chamber, and requires every target within 1e-6 of the legacy predictions. Its two reference files come from the machine that holds the legacy models ([how to make them](affect/README.md#test)).

The public website has an independent check that needs no competition data:

```sh
python -B -m unittest discover -s thymos/tests -v
```

## Team

Scopes were shared; each member led one part.

- Xingshi Liu: data processing and transformations
- David Mazé: scientific paper and white paper
- Magloire Guillet: use-case definition and scoping
- Octave Dumont: model, training and inference stack

## Licence

Copyright (C) 2026 the Democracy-AI team.

The code is free software under the GNU Lesser General Public License, version 3 or any later version, in [COPYING.LESSER](COPYING.LESSER). The LGPL adds its permissions to the GNU General Public License, whose text is in [COPYING](COPYING). This does not cover competition data or third-party material. The Thymos hemicycle photograph is credited in the app: Richard Ying and Tangui Morlier, CC BY-SA 3.0, Wikimedia Commons.
