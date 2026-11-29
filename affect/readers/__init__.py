"""The trained readers under an artifacts folder, and their raw scores on a batch of speeches.

Each reader's folder holds reader.json, {"module", "class", "columns"}, beside its plain files; `write_manifest` is its
one writer. Every reader is loaded and run in a fresh spawned process, which imports that reader's module alone:
LightGBM and torch in one interpreter hang or segfault on macOS whichever comes first (two OpenMP runtimes; the legacy
pipeline ran its encoders in a child process for this reason), so no process of the package ever holds both, and a
spawned process behaves the same on Windows, macOS and Linux. This module imports neither. Readers run in parallel,
one batch chunk per process.
"""

from __future__ import annotations

import importlib
import os
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from affect.core import Language, Reader, languages, read_json, write_json

CHUNK = 50_000  # rows a reader process holds at once: a 50,000-row clean frame weighs about 100 MB
PACKAGE = "affect.readers."  # a manifest names a module of this package, nothing else
MANIFEST = "reader.json"


@dataclass(frozen=True)
class Manifest:
    """What reader.json says of one trained reader: its folder, the module and class that load it, its columns."""

    folder: Path
    module: str
    class_name: str
    columns: tuple[str, ...]

    @classmethod
    def read(cls, folder: Path) -> Manifest:
        """The manifest saved in `folder`."""
        data = read_json(folder / MANIFEST)
        if not data["module"].startswith(PACKAGE):
            raise ValueError(f"{folder / MANIFEST} names {data['module']}, outside {PACKAGE.rstrip('.')}")
        return cls(folder, data["module"], data["class"], tuple(data["columns"]))

    def load(self) -> Reader:
        """The reader itself, through its class's `load`."""
        return getattr(importlib.import_module(self.module), self.class_name).load(self.folder)


def write_manifest(folder: Path, reader: Reader) -> None:
    """Writes folder/reader.json, last in a reader's `save`: a folder is found only once its files are written."""
    kind = type(reader)
    if not kind.__module__.startswith(PACKAGE):
        raise ValueError(f"{kind.__module__}.{kind.__name__} lives outside {PACKAGE.rstrip('.')}")
    write_json(folder / MANIFEST, {"module": kind.__module__, "class": kind.__name__, "columns": list(reader.columns)})


def find(folder: Path, columns: Iterable[str] | None = None) -> list[Manifest]:
    """The manifests under `folder` of the readers writing any of `columns` (every reader when None).

    A requested column no reader writes, or a column two readers write, is an error.
    """
    found = [Manifest.read(p.parent) for p in sorted(folder.glob(f"*/{MANIFEST}"))]
    written = Counter(c for m in found for c in m.columns)
    twice = sorted(c for c, n in written.items() if n > 1)
    if twice:
        raise ValueError(f"columns written by two readers under {folder}: {twice}")
    if columns is None:
        return found
    wanted = set(columns)
    missing = sorted(wanted - written.keys())
    if missing:
        raise FileNotFoundError(f"no reader under {folder} writes {missing}")
    return [m for m in found if wanted & set(m.columns)]


def score(folder: Path, speeches: pd.DataFrame, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Raw scores of a clean frame (speeches.py) by the readers under `folder`, indexed like it.

    Every reader's columns when `columns` is None, else exactly `columns`, in their order.
    """
    manifests = find(folder, columns)
    if speeches.empty or not manifests:
        names = [c for m in manifests for c in m.columns] if columns is None else list(columns)
        return pd.DataFrame({c: pd.Series(dtype=float) for c in names}, index=speeches.index)
    chunks = [speeches.iloc[i : i + CHUNK] for i in range(0, len(speeches), CHUNK)]
    tasks = [(chunk, manifest) for manifest in manifests for chunk in chunks]
    workers = min(len(tasks), os.cpu_count() or 1)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        frames = iter(pool.map(_scores, *zip(*tasks)))
        per_reader = [pd.concat([next(frames) for _ in chunks]) for _ in manifests]
    found = pd.concat(per_reader, axis=1)
    return found if columns is None else found[list(columns)]


def _scores(chunk: pd.DataFrame, manifest: Manifest) -> pd.DataFrame:
    """One reader's raw score columns on one chunk; runs in a process of its own."""
    frame = manifest.load().score(chunk)
    if not set(manifest.columns) <= set(frame.columns) or not frame.index.equals(chunk.index):
        raise ValueError(
            f"{manifest.module}.{manifest.class_name} must return {manifest.columns} indexed like its input"
        )
    return frame[list(manifest.columns)]


def one_language_scores(
    speeches: pd.DataFrame, language: Language, columns: Sequence[str], scores: Callable[[pd.DataFrame], np.ndarray]
) -> pd.DataFrame:
    """The frame of a reader of one language: `scores` of its rows, one array column per column; NaN on other rows."""
    out = pd.DataFrame(np.nan, index=speeches.index, columns=list(columns))
    own = languages(speeches["source"]) == language
    if own.any():
        out.loc[own, list(columns)] = scores(speeches[own])
    return out
