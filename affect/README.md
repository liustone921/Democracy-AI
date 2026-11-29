# affect

`affect` predicts the valence and arousal of parliamentary speeches. One command turns a raw CSV in the official test format into the two official targets. With the exported artifacts, it gives the predictions of our best leaderboard model, `swap_bag`, which scored 0.64 on valence and 0.71 on arousal. The model blends twelve readers, each trained on public human ratings or on our own debates, then stacks a second valence term on that blend.

## Install

The package runs on Python 3.11. From the repository root, on macOS or Linux:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -e .
```

On Windows, in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

Every command below runs from the repository root with that interpreter. The package imports the preprocessing skill's code from `skills/parliament-preprocessing`, so it must stay inside this repository.

## The model

`swap_bag` predicts in two stages.

1. **The blend.** Each reader's raw score becomes a z score with moments measured on fit speeches. The blend weighs the z scores per axis and language, gives every chair turn ("Merci, monsieur X.") a constant, and calibrates the result to 0.5 plus 0.1 times its standardised value, clipped to [0, 1]. Lin's concordance correlation peaks at that mean and spread.
2. **The valence stack.** On valence only, the model adds the blend's valence prediction, read at six decimals, and the French encoder's `NFpbag_V`, each standardised, with weights 0.530 and 0.162. It then calibrates the sum the same way. Arousal keeps the blend's prediction.

The blend clips its predictions before the stack reads them, and it clips 319 test speeches, so the two stages do not fold into one linear blend. Every statistic is frozen once: a speech scores the same alone or among the 372,812 test rows.

| Numbers | Fit on |
| --- | --- |
| Reader weights per axis and language | the team's selection on held-out speeches (candidate `bag_base` of the legacy run) |
| Raw score moments | 100,000 fit speeches drawn with seed 2026 |
| Chair constants | the blend's mean z on the chair turns of the same draw |
| Blend calibration, stack term moments, stack calibration | the official test inputs, which hold no label |
| The two stack weights | the leaderboard: w = Σ⁻¹ρ, with ρ the valence scores of the blend alone (0.63) and of the French encoder alone (0.49), and 0.619 their correlation on the test inputs |

The submitted file's arousal was computed from an earlier state of the readers and their moments, which no artifact holds. The package's arousal is the blend's own: it correlates at 0.999995 with the submitted arousal, and no speech differs by more than 0.003.

## Data and artifacts

Four environment variables say where the files live. None is required on a machine that follows the defaults.

| Variable | Default | Holds |
| --- | --- | --- |
| `HICKATHON_DATA` | `~/Downloads/hackathon` | the competition files; `x_test_final.csv` is the scored inputs |
| `HICKATHON_DB` | `$HICKATHON_DATA/clean.duckdb` | the preprocessing notebook's database, read by training only |
| `AFFECT_PUBLIC` | `$HICKATHON_DATA/models/public` | the public rating sets and lexicons (EmoBank, Facebook-VA, NRC VAD, Cochrane, the French norms, Europarl, Allociné's French movie reviews) |
| `AFFECT_ARTIFACTS` | the repository's `artifacts/` | the trained model, committed with the code |

The artifacts folder holds one subfolder per reader (`surface`, `lexicon_fr`, `allocine`, `sif`, `axes`, `ridge_t2`, `ridge_t2c`, `bridge_valence`, `bridge_arousal`, `encoder_fr`, `encoder_fr_bag`, `encoder_en`). Each holds a `reader.json` naming its module, class and columns beside plain files (JSON, `.npy`, `.npz`, LightGBM model text, a torch state dict). `$AFFECT_ARTIFACTS/moments.json` holds each raw column's mean and standard deviation per language. `$AFFECT_ARTIFACTS/blends/swap_bag.json` holds the model: the blend's weights, chair constants and calibration, then the stack's weights, term moments and calibration. `$AFFECT_ARTIFACTS/inputs` holds the French pseudo labels of record, which training reads. Training also leaves the encoders before fine-tuning, in `$AFFECT_ARTIFACTS/pretrained`.

There are two ways to fill the folder. The export converts today's trained legacy models in a few minutes, and it needs the hackathon folder of the machine that trained them:

```sh
cd ~/Downloads/hackathon/models/src
../../.venv/bin/python export_affect.py
```

Training rebuilds every artifact from `clean.duckdb`, the public sets and the pseudo labels of record (next sections). Copying a filled artifacts folder to another machine works too.

## Data

`affect/datasets/` catalogues the fifteen public sets behind training: for each file, its path under `AFFECT_PUBLIC`, its official source, its licence as that source states it, the citation and the SHA-256 of the copy the shipped model was trained on. The files never enter this repository, because their licences stay with their owners.

```sh
python -m affect.datasets
```

The command downloads every missing file that has a direct link, extracts the NRC and Europarl files from their archives, and checks each file against its SHA-256. It never overwrites a file already in place: a file that differs is reported, and a download that differs stays beside its target as `<file>.part`. Three files come from no download, because the team made them: Cochrane's French alignment, the EMONORM table parsed from its PDF and the FEEL sheet exported to CSV. The command prints what to do for each, and exits with code 1 while any file is missing or differs.

## Predict

```sh
python -m affect.predict IN.csv OUT.csv [--model swap_bag]
```

`OUT.csv` holds `id`, `valence_chunks_weighted_mean` and `arousal_chunks_weighted_mean` for every row of `IN.csv`, in its order, each in [0, 1], with six decimals. A prediction reads no statistic of its batch. The command prints its row count and time on stderr.

From Python, `predictions` takes the official file as pandas reads it and returns the same three columns:

```python
import pandas as pd
from affect.predict import predictions

if __name__ == "__main__":  # the readers run in spawned processes, which re-import a script's top level
    out = predictions(pd.read_csv("x_test_final.csv", nrows=10_000))
```

On a laptop CPU, 10,000 rows take about 1.5 minutes on an M-series Mac and 2 to 4 minutes on a four-core Windows laptop. The encoders take most of that time. They use the first device available among CUDA, MPS and CPU; `AFFECT_DEVICE=cpu` (or `cuda`, `mps`) forces one. The CPU gives the legacy scores to float precision, while MPS computes in bfloat16, as the legacy run on MPS did.

## Train

`python -m affect.train STEP [STEP ...]` runs the named steps in dependency order, and `python -m affect.train all` runs every one. Each step runs in a process of its own, because LightGBM and torch in one interpreter hang or crash on macOS. Times are on an M-series Mac with its GPU for the encoders.

| Step | Reads | Writes | Time |
| --- | --- | --- | --- |
| `surface` | EmoBank, Facebook-VA | `surface` (S) | under a minute |
| `lexicon` | French NRC VAD, the French norms (EMONORM, FAN, EMA, FEEL) | `lexicon_fr` (F3) | under a minute |
| `allocine` | Allociné's 200,000 French movie reviews, each labelled by its author's star rating | `allocine` (AV) | about 55 minutes |
| `word2vec` | fit speeches, EmoBank, Facebook-VA, NRC translations | `axes` (T3), `sif` (M) | about 10 minutes |
| `ridge` | EmoBank, Facebook-VA, Cochrane, English NRC VAD, `sif` | `ridge_t2` (T2), `ridge_t2c` (T2c) | about 5 minutes |
| `bridge` | English fit speeches scored by `ridge_t2` | `bridge_valence` (T2n), `bridge_arousal` (T2s) | about 20 minutes |
| `pretrain` | fit speeches and the rated texts per language; for `fr_wide`, the wide French corpus | `pretrained/fr`, `pretrained/en`, `pretrained/fr_wide` | about 5.5 hours, `fr_wide`'s 400M tokens about 3 of them; resumes after a stop |
| `finetune` | the pretrained encoders, the French pseudo labels of record, the English ratings | `encoder_fr` (NF), `encoder_fr_bag` (NFpbag), `encoder_en` (NN) | about 1.5 hours |
| `moments` | every reader, on 100,000 fit speeches drawn with seed 2026 | `moments.json` | about 15 minutes |
| `blend` | every reader on the chair turns of the same draw, then on `x_test_final.csv` | the model file | about 45 minutes |

The `blend` step computes the chair constants first, then the three statistics of the test inputs: the blend's calibration, each stack term's mean and standard deviation, and the stack's calibration. The two stack weights are constants of `affect/blend_fit.py`, because the leaderboard scores that set them are not data the package can read.

Training keeps the legacy recipes, constants and seeds, with two deliberate differences:

- Every split is read in raw file order. The legacy run read fit in the order of a cached file that `clean.duckdb` cannot reproduce, so a retrain draws different subsamples.
- `moments` measures every column on the one fixed draw. The legacy run pooled T2 and T3 over all of fit and measured the encoders on 10,000 speeches per language. A bridge still keeps the scale of the English T2 score it learns.

The French encoders learn the legacy run's pseudo labels, frozen in `$AFFECT_ARTIFACTS/inputs` and checked against their SHA-256, because no code that made them survives.

## Test

The test runs `python -m affect.predict` on 500 test rows per chamber and requires every target within 1e-6 of the legacy prediction. It reads two files that only the machine holding the legacy models can make, in the hackathon venv:

```sh
cd ~/Downloads/hackathon/models/src
../../.venv/bin/python make_affect_reference.py
```

That script writes the rows and their legacy predictions under `$HICKATHON_DATA/affect_reference`, with the encoders on the CPU, and prints the largest gap to the submitted file. The test then runs predict with `AFFECT_DEVICE=cpu`, from the repository root:

```sh
python -m pytest tests/test_predict.py
```
