# affect

`affect` predicts the valence and arousal of parliamentary speeches. One command turns a raw CSV in the official test format into the two official targets; with the exported artifacts, it gives today's model's predictions (`p0na_rechair`). The model is a weighted blend of ten readers, each trained on public human ratings or on our own debates.

## Install

The package runs on Python 3.11. From the repository root, on macOS or Linux:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r affect/requirements.txt
```

On Windows, in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r affect\requirements.txt
```

Every command below runs from the repository root with that interpreter. The package imports the preprocessing skill's code from `skills/parliament-preprocessing`, so it must stay inside this repository.

## Data and artifacts

Four environment variables say where the files live. None is required on a machine that follows the defaults.

| Variable | Default | Holds |
| --- | --- | --- |
| `HICKATHON_DATA` | `~/Downloads/hackathon` | the competition files; `x_test_final.csv` is the scored inputs |
| `HICKATHON_DB` | `$HICKATHON_DATA/clean.duckdb` | the preprocessing notebook's database, read by training only |
| `AFFECT_PUBLIC` | `$HICKATHON_DATA/models/public` | the public rating sets and lexicons (EmoBank, Facebook-VA, NRC VAD, Cochrane, the French norms, Europarl) |
| `AFFECT_ARTIFACTS` | `$HICKATHON_DATA/affect_artifacts` | the trained model |

The artifacts folder holds one subfolder per reader (`surface`, `lexicon_fr`, `sif`, `axes`, `ridge_t2`, `ridge_t2c`, `bridge_valence`, `bridge_arousal`, `encoder_fr`, `encoder_en`), each with a `reader.json` naming its module, class and columns beside plain files (JSON, `.npy`, `.npz`, LightGBM model text, a torch state dict). `$AFFECT_ARTIFACTS/moments.json` holds each raw column's mean and standard deviation per language, and `$AFFECT_ARTIFACTS/blends/p0na_rechair.json` holds the blend's weights, chair constants and calibration. Training also leaves the encoders before fine-tuning, in `$AFFECT_ARTIFACTS/pretrained/fr` and `$AFFECT_ARTIFACTS/pretrained/en`.

There are two ways to fill the folder. The export converts today's trained legacy models, and it needs the hackathon folder of the machine that trained them. It takes a few minutes, plus about an hour the first time, when it computes the calibration over the 372,812 test rows on the CPU:

```sh
cd ~/Downloads/hackathon/models/src
../../.venv/bin/python export_affect.py
```

Training rebuilds every artifact from `clean.duckdb` and the public sets (next section). Copying a filled artifacts folder to another machine works too.

## Predict

```sh
python -m affect.predict IN.csv OUT.csv [--model p0na_rechair]
```

`OUT.csv` holds `id`, `valence_chunks_weighted_mean` and `arousal_chunks_weighted_mean` for every row of `IN.csv`, in its order, each in [0, 1], with six decimals. A prediction reads no statistic of its batch, so a speech scores the same alone or among the 372,812 test rows. The command prints its row count and time on stderr.

On a laptop CPU, 10,000 rows take about 1.5 minutes on an M-series Mac and 2 to 4 minutes on a four-core Windows laptop. The two encoders take three quarters of that time. The encoders use the first device available among CUDA, MPS and CPU; `AFFECT_DEVICE=cpu` (or `cuda`, `mps`) forces one. The CPU gives the legacy scores to float precision, while MPS computes in bfloat16, as the legacy run on MPS did.

## Train

`python -m affect.train STEP [STEP ...]` runs the named steps in dependency order, and `python -m affect.train all` runs every one. Each step runs in a process of its own, because LightGBM and torch in one interpreter hang or crash on macOS. Times are on an M-series Mac with its GPU for the encoders.

| Step | Reads | Writes | Time |
| --- | --- | --- | --- |
| `surface` | EmoBank, Facebook-VA | `surface` (S) | under a minute |
| `lexicon` | French NRC VAD, the French norms (EMONORM, FAN, EMA, FEEL) | `lexicon_fr` (F3) | under a minute |
| `word2vec` | fit speeches, EmoBank, Facebook-VA, NRC translations | `axes` (T3), `sif` (M) | about 10 minutes |
| `ridge` | EmoBank, Facebook-VA, Cochrane, English NRC VAD, `sif` | `ridge_t2` (T2), `ridge_t2c` (T2c) | about 5 minutes |
| `bridge` | English fit speeches scored by `ridge_t2` | `bridge_valence` (T2n), `bridge_arousal` (T2s) | about 20 minutes |
| `pretrain` | fit speeches and the rated texts, per language | `pretrained/fr`, `pretrained/en` | about 2.5 hours; resumes after a stop |
| `finetune` | the pretrained encoders, the French fit speeches' pseudo labels, the English ratings | `encoder_fr` (NF), `encoder_en` (NN) | about 1 hour |
| `moments` | every reader, on 100,000 fit speeches drawn with seed 2026 | `moments.json` | about 15 minutes |
| `blend` | every reader on the same draw, then on `x_test_final.csv` | the blend file | about 45 minutes |

The `blend` step computes the chair constants first: a chair turn ("Merci, monsieur X.") gets the blend's mean on the chair turns of the draw, per language. Then it computes the calibration: the blend's mean and standard deviation over the official test inputs, which read no label, so that every prediction is 0.5 plus 0.1 times its standardised blend. Lin's concordance correlation peaks at that mean and spread.

Training keeps the legacy recipes, constants and seeds, with three deliberate differences:

- The French encoder learns pseudo labels made inside the package: the blend's French z scores of every French fit speech, the encoder columns removed and the other weights rescaled to sum to one per axis. The legacy labels came from an older blend that no reader of this package reproduces. The exported encoder is today's, so predictions still match.
- Every split is read in raw file order. The legacy run read fit in the order of a cached file that `clean.duckdb` cannot reproduce, so a retrain draws different subsamples.
- `moments` measures every column on the one fixed draw. The legacy run pooled T2 and T3 over all of fit and measured the encoders on 10,000 speeches per language. A bridge still keeps the scale of the English T2 score it learns.

The encoders pretrain on fit speeches and the rated texts (`Corpus.FIT`, today's encoders' corpus). `Corpus.WIDE` adds holdout_time, dev outside dev_unseen and Europarl; it is the option of the run in progress and is set in `affect/encoder/pretrain.py`'s `Settings`.

## Test

The test runs `python -m affect.predict` on the first 2,000 rows of `x_test_final.csv` and requires every target within 1e-6 of the legacy prediction. It reads two files that only the machine holding the legacy models can make, in the hackathon venv:

```sh
cd ~/Downloads/hackathon/models/src
../../.venv/bin/python make_affect_reference.py
```

That script writes the rows and their legacy predictions under `$HICKATHON_DATA/affect_reference`, with the encoders on the CPU. The test then runs predict with `AFFECT_DEVICE=cpu`, from the repository root:

```sh
python -m pytest tests/test_predict.py
```
