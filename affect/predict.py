"""python -m affect.predict IN.csv OUT.csv [--model swap_bag], or `predictions(frame)`: the jury's entry points.

IN is a raw CSV in the official test format; OUT gets id and the two official targets, each in [0, 1], in IN's order.
`predictions` takes the same file as pandas reads it and returns that frame of predictions.
A prediction reads no statistic of its batch: z with the fit moments, the stack's frozen moments and calibrations.
The parent process imports neither torch nor LightGBM (readers/__init__.py says why), so neither is imported below.
"""

# The clock starts with the process: imports, loading and the CSV parse are part of the time it prints.
import time

START = time.perf_counter()

import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd

from affect import blend_fit, paths, readers, speeches
from affect.core import DECIMALS, Axis, Inputs, Moments, Stack


def predict(frame: pd.DataFrame, artifacts: Path, model: str) -> pd.DataFrame:
    """id and the two official targets of every speech of a clean frame (speeches.py), in its order."""
    stack = Stack.load(paths.blend_file(artifacts, model))
    moments = Moments.load(paths.moments_file(artifacts))
    out = stack.predict(Inputs.of(readers.score(artifacts, frame, stack.columns()), frame, moments))
    return pd.DataFrame({"id": frame.id.to_numpy(), **{a.target: out[a] for a in Axis}})


def predictions(raw: pd.DataFrame, artifacts: Path = paths.ARTIFACTS, model: str = blend_fit.MODEL) -> pd.DataFrame:
    """id and the two official targets of every row of a raw frame in the official test format, in its order.

    `raw` is the official file as pandas reads it with every field kept as written, for example
    pd.read_csv("x_test_final.csv", nrows=10_000, dtype=str, keep_default_na=False). It is
    written to a temporary CSV that the command's own parse reads (speeches.from_csv), so a row scores the same from a
    frame or a file. The readers run in spawned processes: a script calls this under `if __name__ == "__main__":`.
    """
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "speeches.csv"
        raw.to_csv(path, index=False)
        return predict(speeches.from_csv(path), artifacts, model)


def main() -> None:
    """Reads IN, writes OUT at DECIMALS (the submitted files' format), says rows and seconds on stderr."""
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("input", type=Path, help="raw CSV in the official test format")
    cli.add_argument("output", type=Path, help="CSV of id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean")
    cli.add_argument("--model", default=blend_fit.MODEL, help="a model under $AFFECT_ARTIFACTS/blends")
    args = cli.parse_args()
    out = predict(speeches.from_csv(args.input), paths.ARTIFACTS, args.model)
    out.to_csv(args.output, index=False, float_format=f"%.{DECIMALS}f")
    print(f"{len(out)} rows in {time.perf_counter() - START:.1f} s from process start", file=sys.stderr)


if __name__ == "__main__":
    main()
