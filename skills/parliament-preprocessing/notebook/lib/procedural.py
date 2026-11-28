"""The validated procedural detector's flags: built over every row, joined to every record, spot-checked."""

import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from . import text_rules as T
from .config import PROCEDURAL, PROCEDURAL_FLAGS
from .db import Connection, WorkFile, copy_parquet, scalar, sql_list
from .inputs import csv_digests, parquet_copy, record_id

# The validated detector lives beside the notebook, in scripts/procedural, and imports its ruleset by that path.
DETECTOR = Path(__file__).resolve().parents[2] / "scripts" / "procedural"
sys.path.insert(0, str(DETECTOR))
import rules

CATEGORIES = rules.CATEGORIES
CLASSIFIED_AGAIN = 100  # one record in 100 goes through the detector again to prove the join
# A flag file is rebuilt whenever a rule changes: its tag digests the detector's code.
RULES_DIGEST = hashlib.sha256(b"".join(f.read_bytes() for f in sorted(DETECTOR.rglob("*.py")))).hexdigest()
FLAG_KEY = {  # the key join_procedural reads: the official id, or italia-<row_index_raw>
    "x_train_final.csv": ("id", "source"),
    "x_test_final.csv": ("id", "source"),
    "x_Italia.csv": ("'italia-' || file_row_number", "'italia'"),
}
CHUNK = 20_000  # rows per task of the worker pool
FLAGS = " UNION ALL ".join(
    f"SELECT '{d}' AS dataset, key::VARCHAR AS key, category, rule_id, candidate FROM read_parquet('{PROCEDURAL / f}')"
    for d, f in PROCEDURAL_FLAGS.items()
)


def classify_chunk(rows: tuple[list[str], list[str]]) -> list[tuple[str, str | None, bool, str | None, str | None]]:
    """rules.classify on one chunk of texts and sources; runs in a worker process."""
    return [(v.category.value, v.rule_id, v.candidate, v.prefix, v.stage) for v in map(rules.classify, *rows)]


def classify_copy(con: Connection, dataset: str) -> pd.DataFrame:
    """The detector's verdict on every row of a Parquet copy, in file order, over all cores."""
    key, source = FLAG_KEY[dataset]
    df = con.execute(f"""SELECT {key} AS key, {source} AS source, coalesce(clean_text, '') AS text
        FROM read_parquet('{parquet_copy(dataset)}', file_row_number = true) ORDER BY file_row_number""").df()
    chunks = [(list(df.text[i : i + CHUNK]), list(df.source[i : i + CHUNK])) for i in range(0, len(df), CHUNK)]
    with ProcessPoolExecutor() as pool:
        verdicts = [v for part in pool.map(classify_chunk, chunks) for v in part]
    out = pd.DataFrame(verdicts, columns=["category", "rule_id", "candidate", "speaker_prefix", "stage_directions"])
    out.insert(0, "key", df.key)
    return out


def write_flags(con: Connection, dataset: str, path: Path, tag: str) -> None:
    con.register("_flags", classify_copy(con, dataset))
    copy_parquet(
        con,
        """SELECT key, category::VARCHAR AS category, rule_id::VARCHAR AS rule_id, candidate::BOOLEAN AS candidate,
        speaker_prefix::VARCHAR AS speaker_prefix, stage_directions::VARCHAR AS stage_directions FROM _flags""",
        path,
        tag,
    )
    con.unregister("_flags")


def flag_files(con: Connection) -> list[WorkFile]:
    """procedural/flags_<corpus>.parquet: rules.classify over every row of each speech CSV, keyed as the join reads."""
    sha = csv_digests(con)

    def file(dataset: str, name: str) -> WorkFile:
        path, tag = PROCEDURAL / name, T.digest(f"{sha[dataset]}\n{RULES_DIGEST}")
        return WorkFile(path, tag, lambda: write_flags(con, dataset, path, tag))

    return [file(d, name) for d, name in PROCEDURAL_FLAGS.items()]


def join_procedural(con: Connection) -> pd.DataFrame:
    """speech_procedural from the detector's final flags, procedural/flags_*.parquet, exactly one flag per record.

    A flag is keyed by the official id for train and test, italia-<row_index_raw> for Italy. One record in
    CLASSIFIED_AGAIN goes through rules.classify again; its category and rule must equal the joined flag.
    """
    con.execute(f"""CREATE OR REPLACE TABLE speech_procedural AS SELECT r.record_key,
        f.category AS procedural_category, f.rule_id AS procedural_rule_id, f.candidate AS procedural_candidate
        FROM speech_raw r LEFT JOIN ({FLAGS}) f ON f.dataset = r.dataset AND f.key = {record_id("italia")}""")
    n, keys, missing, unknown = con.execute(f"""SELECT count(*), count(DISTINCT record_key),
        count(*) - count(procedural_category),
        count(*) FILTER (WHERE procedural_category NOT IN {sql_list(CATEGORIES)}) FROM speech_procedural""").fetchone()
    flagged = scalar(con, f"SELECT count(*) FROM ({FLAGS})")
    assert n == keys == flagged and missing == unknown == 0, (
        f"procedural flags: {n} rows, {keys} keys, {flagged} flags, {missing} unmatched, {unknown} unknown categories"
    )
    df = con.execute(f"""SELECT r.dataset, r.source, r.clean_text, p.procedural_category, p.procedural_rule_id
        FROM speech_raw r JOIN speech_procedural p USING (record_key)
        WHERE hash(r.record_key) % {CLASSIFIED_AGAIN} = 0""").df()
    again = [rules.classify(t, s) for t, s in zip(df.clean_text, df.source)]
    df["agrees"] = [
        (v.category, v.rule_id) == (c, r if isinstance(r, str) else None)
        for v, c, r in zip(again, df.procedural_category, df.procedural_rule_id)
    ]
    assert df.agrees.all(), df[~df.agrees].head()
    records = con.execute("SELECT dataset, count(*) AS records_flagged FROM speech_raw GROUP BY dataset").df()
    return records.merge(df.groupby("dataset").agrees.agg(classified_again="size", agreeing="sum").reset_index())


def reaction_check(con: Connection) -> pd.DataFrame:
    """The flags of the commonest reactions; raises if one is marked chair or formula."""
    reactions = con.execute("""SELECT t.text_for_model, p.procedural_category, count(*) AS n_rows
        FROM speech_text t JOIN speech_procedural p USING (record_key)
        WHERE t.text_for_model IN ('Très bien !', 'C''est vrai !', 'Bravo !', 'Hear, hear.')
        GROUP BY ALL ORDER BY ALL""").df()
    assert not reactions.procedural_category.isin(["chair_procedural", "formula_opinion"]).any(), (
        "a reaction marked procedural"
    )
    return reactions
