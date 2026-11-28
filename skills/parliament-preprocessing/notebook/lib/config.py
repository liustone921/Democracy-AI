"""The run configuration: where the data lives (HICKATHON_DATA, HICKATHON_DB) and the rules every step shares."""

import os
from dataclasses import dataclass, fields
from enum import StrEnum
from pathlib import Path

from . import text_rules
from .db import sql_list

ROOT = Path(os.environ.get("HICKATHON_DATA", "~/Downloads/hackathon")).expanduser()
DATABASE = Path(os.environ.get("HICKATHON_DB", ROOT / "clean.duckdb")).expanduser()
SPLITS = ROOT / "splits"
PARQUET = ROOT / "parquet"
PROCEDURAL = ROOT / "procedural"
TEMPLATE = ROOT / "y_test_zero.csv"
FEATURE_DICTIONARY = ROOT / "Features_dictionary_EN_FR.xlsx"
THEME_DICTIONARY = ROOT / "dictionnaire_thematiques_parlement.xlsx"
SPEECH = {"x_train_final.csv": "train", "x_test_final.csv": "test", "x_Italia.csv": "italia"}
INPUTS = {
    **SPEECH,
    TEMPLATE.name: "template",
    "sample_x_test.csv": "sample",
    FEATURE_DICTIONARY.name: "feature_dictionary",
    THEME_DICTIONARY.name: "theme_dictionary",
}
PROCEDURAL_FLAGS = {
    "x_train_final.csv": "flags_train.parquet",
    "x_test_final.csv": "flags_test.parquet",
    "x_Italia.csv": "flags_italia.parquet",
}
ITALIA_HOLDOUT_FROM = "2021-01-01"


class Split(StrEnum):
    FIT = "fit"
    DEV = "dev"
    HOLDOUT_TIME = "holdout_time"
    TEST = "test"


@dataclass(frozen=True)
class Window:
    """A date window, its first day in and its first day out."""

    start: str
    end: str

    def contains(self, column: str) -> str:
        return f"{column} >= DATE '{self.start}' AND {column} < DATE '{self.end}'"

    def __str__(self) -> str:
        return f"{self.start} <= date_parsed < {self.end}"


def split_is(*splits: Split) -> str:
    """Condition on a table carrying the split column."""
    return f"split IN {sql_list(splits)}"


def record_in(*splits: Split) -> str:
    """Condition on a table keyed by record_key, through speech_split."""
    return f"record_key IN (SELECT record_key FROM speech_split WHERE {split_is(*splits)})"


ANALYSIS_WINDOW = Window("2008-01-01", "2020-01-01")
RESEARCH_SPLITS = (Split.FIT, Split.HOLDOUT_TIME)  # skill « Data discipline »: research never reads dev nor the test
RESEARCH = split_is(*RESEARCH_SPLITS)
RESEARCH_ROW = record_in(*RESEARCH_SPLITS)
FIT_ROW = record_in(Split.FIT)  # a model decision reads fit alone


@dataclass(frozen=True)
class RunConfig:
    """What run_config records of this build's configuration."""

    database: Path = DATABASE
    analysis_window: Window = ANALYSIS_WINDOW
    research_rows: str = RESEARCH
    procedural_flags: str = ", ".join(PROCEDURAL_FLAGS.values())
    italia_holdout_from: str = ITALIA_HOLDOUT_FROM
    video_pattern: str = text_rules.VIDEO
    video_parenthesized_pattern: str = text_rules.VIDEO_PAREN

    def items(self) -> dict[str, str]:
        return {f.name: str(getattr(self, f.name)) for f in fields(self)}
