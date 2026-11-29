"""End to end: affect.predict and inference.py on 500 official test rows per chamber give swap_bag's legacy predictions.

~/Downloads/hackathon/models/src/make_affect_reference.py writes both inputs under $HICKATHON_DATA/affect_reference:
the rows (the header and the first 500 records of each chamber in x_test_final.csv) and the legacy path's predictions
on them at full precision, encoders on the CPU, with the stack's statistics frozen on the full test. Predict runs on
the CPU too (AFFECT_DEVICE=cpu), so both sides score in float32 on one device and read the same bytes.
Run from the repo root: python -m pytest tests/test_predict.py
"""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from affect import blend_fit, paths
from affect.core import Axis

ROWS = 2_000
FOLDER = paths.DATA / "affect_reference"
TOLERANCE = 1e-6  # predict writes 6 decimals, a rounding of at most 5e-7: the port keeps the other half
REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("entry", [["-m", "affect.predict"], ["inference.py"]], ids=["module", "inference"])
def test_predict_matches_legacy(tmp_path: Path, entry: list[str]) -> None:
    """Every id in input order, every target finite, in [0, 1] and within 1e-6 of the legacy prediction."""
    rows, reference = FOLDER / f"x_test_mix{ROWS}.csv", FOLDER / f"{blend_fit.MODEL}_mix{ROWS}.csv"
    assert rows.exists() and reference.exists(), f"run make_affect_reference.py in the hackathon venv: {FOLDER}"
    out = tmp_path / "predictions.csv"
    env = {**os.environ, "AFFECT_DEVICE": "cpu"}
    command = [sys.executable, *entry, str(rows), str(out)]
    subprocess.run(command, cwd=REPO, env=env, check=True, timeout=1800)
    got, want = pd.read_csv(out), pd.read_csv(reference)
    targets = [a.target for a in Axis]
    assert list(got.columns) == ["id", *targets]
    assert got.id.tolist() == want.id.tolist() and len(got) == ROWS
    assert got[targets].notna().all().all() and got[targets].stack().between(0, 1).all()
    gap = (got[targets] - want[targets]).abs().max(axis=1).rename("gap")
    side = pd.concat([want.id, want[targets].add_suffix("_legacy"), got[targets].add_suffix("_affect"), gap], axis=1)
    off = side[gap > TOLERANCE]
    assert off.empty, f"{len(off)} of {ROWS} rows differ by more than {TOLERANCE}:\n{off.head(20).to_string()}"
