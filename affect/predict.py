"""python -m affect.predict IN.csv OUT.csv [--model p0na_rechair]: the jury's entry point.

IN is a raw CSV in the official test format; OUT gets id and the two official targets, each in [0, 1], in IN's order.
A prediction reads no statistic of its batch: z with the fit moments, the blend's frozen calibration. The parent
process imports neither torch nor LightGBM (readers/__init__.py says why), so neither appears among the imports below.
"""

# The clock starts with the process: imports, loading and the CSV parse are part of the time it prints.
import time

START = time.perf_counter()

import argparse
import sys
from pathlib import Path

import pandas as pd

from affect import blend_fit, paths, readers, speeches
from affect.core import Axis, Blend, Inputs, Moments


def predict(frame: pd.DataFrame, artifacts: Path, model: str) -> pd.DataFrame:
    """id and the two official targets of every speech of a clean frame (speeches.py), in its order."""
    blend = Blend.load(paths.blend_file(artifacts, model))
    moments = Moments.load(paths.moments_file(artifacts))
    out = blend.predict(Inputs.of(readers.score(artifacts, frame, blend.columns()), frame, moments))
    return pd.DataFrame({"id": frame.id.to_numpy(), **{a.target: out[a] for a in Axis}})


def main() -> None:
    """Reads IN, writes OUT with six decimals (the submitted files' format), says rows and seconds on stderr."""
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("input", type=Path, help="raw CSV in the official test format")
    cli.add_argument("output", type=Path, help="CSV of id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean")
    cli.add_argument("--model", default=blend_fit.MODEL, help="a blend under $AFFECT_ARTIFACTS/blends")
    args = cli.parse_args()
    out = predict(speeches.from_csv(args.input), paths.ARTIFACTS, args.model)
    out.to_csv(args.output, index=False, float_format="%.6f")
    print(f"{len(out)} rows in {time.perf_counter() - START:.1f} s from process start", file=sys.stderr)


if __name__ == "__main__":
    main()
