"""The live exam's entry point: the first 10,000 rows of a CSV in the official format, scored by the trained model.

python inference.py [train.csv] [predictions.csv]

The rows are read with pandas, as the organisers ask, then scored by affect.predict.predictions, the same parse and
model as `python -m affect.predict`. The trained model is the repository's `artifacts/` folder.
"""

import sys
import time
from pathlib import Path

import pandas as pd

from affect.core import DECIMALS
from affect.predict import predictions

ROWS = 10_000


def main() -> None:
    """Reads the first ROWS rows, writes id and the two targets, says the row count and the time on stderr."""
    source = Path(sys.argv[1] if len(sys.argv) > 1 else "train.csv")
    target = Path(sys.argv[2] if len(sys.argv) > 2 else "predictions.csv")
    start = time.perf_counter()
    df = pd.read_csv(source, nrows=ROWS, dtype=str, keep_default_na=False)  # every field as written
    out = predictions(df)
    out.to_csv(target, index=False, float_format=f"%.{DECIMALS}f")
    print(f"{len(out)} rows scored in {time.perf_counter() - start:.1f} s, written to {target}", file=sys.stderr)


if __name__ == "__main__":
    main()
