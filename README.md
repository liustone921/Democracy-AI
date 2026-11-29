# Democracy-AI

> The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center

Built for Hi!ckathon #7 (Hi! PARIS, theme AI & Democracy; the organisers' repositories: https://github.com/hi-paris).

Democracy-AI predicts the valence and arousal of parliamentary speeches in French and English, from the Assemblée nationale, the Sénat, the House of Commons and the US Congress. Our best leaderboard model, `swap_bag`, scored 0.64 on valence and 0.71 on arousal. It blends twelve readers, each trained on public human ratings or on our own debates, then stacks a second valence term on that blend.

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
| `docs/` | the exploratory analysis of the competition files |
| `web/` | the public web demonstration, on synthetic data only ([documentation](web/README.md)) |

## Train

Training runs in two stages. The cleaning notebook builds `clean.duckdb` from the competition files, which it reads from `HICKATHON_DATA` (default `~/Downloads/hackathon`): the competition data never enters the repository. `affect.train` then rebuilds every artifact from that database and the public rating sets.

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

## Team

Scopes were shared; each member led one part.

- Xingshi Liu: data processing and transformations
- David Mazé: scientific paper and white paper
- Magloire Guillet: use-case definition and scoping
- Octave Dumont: model, training and inference stack

## Licence

Copyright (C) 2026 the Democracy-AI team.

The code is free software under the GNU Lesser General Public License, version 3 or any later version, in [COPYING.LESSER](COPYING.LESSER). The LGPL adds its permissions to the GNU General Public License, whose text is in [COPYING](COPYING). The `web/` folder keeps its own MIT licence ([web/dist/LICENSE.txt](web/dist/LICENSE.txt)). Neither licence covers the competition data or third-party material.
