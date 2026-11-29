"""Predicts valence and arousal with `affect` on a sample of fit, dev and holdout_time (Task 2, step 1).

Two samples, drawn from the three splits together (the official test is never read):
  A. --per-group N     : N speeches at random per chamber and year      -> trends, figure, topics, elections
  B. --days-per-year K : every speech of K sitting days per chamber/year -> contagion (consecutive speeches)
A speech drawn in both is predicted once; the flags in_a and in_b say which sample it belongs to.

Run from the root of the Democracy-AI repository, with the venv that already runs `python -m affect.predict`:

    --per-group 2000 --days-per-year 5

Writes one Parquet per chunk of 50,000 speeches under the output folder (a stopped run resumes where it stopped:
run the same command again), then <out>/predictions_all.parquet with: id, source, split, date, year, row_index_raw,
procedural_category, words, the theme_* columns, in_a, in_b, valence, arousal.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from affect import blend_fit, paths, speeches
from affect.core import Chamber
from affect.predict import predict
from affect.speeches import Split

SPLITS = (Split.FIT, Split.DEV, Split.HOLDOUT)
CHUNK = 50_000
SEED = 2026


def index() -> pd.DataFrame:
    """One light row per speech of the three splits: id, chamber, split, date, year, position in the raw file."""
    parts = []
    with duckdb.connect(str(paths.DATABASE), read_only=True) as con:
        for split in SPLITS:
            part = con.execute(f"SELECT id, source, date_parsed, row_index_raw FROM {split.view}").df()
            part["split"] = split.value
            parts.append(part)
    frame = pd.concat(parts, ignore_index=True)
    frame["date"] = pd.to_datetime(frame.date_parsed).dt.date
    frame["year"] = pd.to_datetime(frame.date_parsed).dt.year
    frame = frame[frame.source.isin([c.value for c in Chamber])]  # the four chambers the model reads; Italy has none
    return frame.drop(columns="date_parsed").dropna(subset=["year"])


def sample_speeches(frame: pd.DataFrame, per_group: int) -> set[int]:
    """Sample A: at most `per_group` speeches per chamber and year, at random with a fixed seed."""
    if per_group <= 0:
        return set()
    drawn = frame.groupby(["source", "year"], group_keys=False).apply(
        lambda g: g.sample(min(len(g), per_group), random_state=SEED)
    )
    return set(drawn.id)


def sample_days(frame: pd.DataFrame, days: int) -> set[int]:
    """Sample B: every speech of `days` sitting days per chamber and year, the days drawn with a fixed seed."""
    if days <= 0:
        return set()
    rng = np.random.default_rng(SEED)
    chosen = []
    for (_, _), group in frame.groupby(["source", "year"]):
        dates = np.sort(group.date.unique())
        picked = rng.choice(dates, size=min(days, len(dates)), replace=False)
        chosen.append(group[group.date.isin(picked)])
    return set(pd.concat(chosen).id)


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Writes a frame to Parquet through DuckDB, so that no extra package is needed."""
    with duckdb.connect() as con:
        con.register("frame", frame)
        con.execute(f"COPY frame TO '{path.as_posix()}' (FORMAT PARQUET)")


def main() -> None:
    """Draws both samples, predicts them split by split in resumable chunks, then writes predictions_all.parquet."""
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--per-group", type=int, default=5000, help="sample A: speeches per chamber and year (0 = none)")
    cli.add_argument(
        "--days-per-year", type=int, default=10, help="sample B: sitting days per chamber and year (0 = none)"
    )
    cli.add_argument("--out", type=Path, default=None, help="output folder (default: predictions_g<N>_d<K>)")
    args = cli.parse_args()
    out_dir = args.out or Path(f"predictions_g{args.per_group}_d{args.days_per_year}")
    out_dir.mkdir(exist_ok=True)
    start = time.perf_counter()

    light = index()
    in_a, in_b = sample_speeches(light, args.per_group), sample_days(light, args.days_per_year)
    light = light[light.id.isin(in_a | in_b)].assign(in_a=lambda f: f.id.isin(in_a), in_b=lambda f: f.id.isin(in_b))
    print(f"sample A: {len(in_a):,} speeches, sample B: {len(in_b):,}, to predict: {len(light):,}", file=sys.stderr)
    print(light.groupby("source").size().to_string(), file=sys.stderr)

    for split in SPLITS:
        keep = light[light.split == split.value]
        if keep.empty:
            continue
        frame = speeches.load_split(split)
        frame = frame[frame.id.isin(set(keep.id))].reset_index(drop=True)
        info = keep.set_index("id").loc[frame.id]
        print(f"{split.value}: {len(frame):,} speeches", file=sys.stderr)
        for first in range(0, len(frame), CHUNK):
            path = out_dir / f"part-{split.value}-{first // CHUNK:04d}.parquet"
            if path.exists():
                continue
            part = frame.iloc[first : first + CHUNK].reset_index(drop=True)
            meta = info.iloc[first : first + CHUNK].reset_index(drop=True)
            scores = predict(part, paths.ARTIFACTS, blend_fit.MODEL)
            themes = [c for c in part.columns if c.startswith("theme_")]
            out = part[["id", "source", "procedural_category", "words", *themes]].copy()
            out.insert(2, "split", split.value)
            out.insert(3, "date", meta.date.to_numpy())
            out.insert(4, "year", meta.year.astype("int16").to_numpy())
            out.insert(5, "row_index_raw", meta.row_index_raw.to_numpy())
            out["in_a"], out["in_b"] = meta.in_a.to_numpy(), meta.in_b.to_numpy()
            out["valence"] = scores["valence_chunks_weighted_mean"].to_numpy(np.float32)
            out["arousal"] = scores["arousal_chunks_weighted_mean"].to_numpy(np.float32)
            write_parquet(out, path)
            done = min(first + CHUNK, len(frame))
            print(f"  {done:,}/{len(frame):,}  ({time.perf_counter() - start:.0f} s)", file=sys.stderr)
        del frame

    with duckdb.connect() as con:
        con.execute(f"""COPY (SELECT * FROM read_parquet('{out_dir.as_posix()}/part-*.parquet', union_by_name = true)
                              ORDER BY source, date, row_index_raw)
                        TO '{(out_dir / "predictions_all.parquet").as_posix()}' (FORMAT PARQUET)""")
    print(f"done in {time.perf_counter() - start:.0f} s: {out_dir / 'predictions_all.parquet'}", file=sys.stderr)


if __name__ == "__main__":
    main()
