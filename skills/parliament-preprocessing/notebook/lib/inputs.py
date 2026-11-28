"""Inputs of 01_clean_data.ipynb: the run record, the manifest, the Parquet copies, identity, the raw audit and the
dates."""

import hashlib
import platform
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from . import text_rules as T
from .config import INPUTS, PARQUET, ROOT, SPEECH, TEMPLATE, RunConfig
from .db import Connection, WorkFile, column_profile, copy_parquet, scalar, verify, write
from .features import Bounds

IDENTITY = ("id", "clean_text", "date", "source")
NEVER_NULL = "__never_null__"
REQUIREMENTS = Path(__file__).resolve().parent.parent / "requirements.txt"
# The team's Parquet copies typed each column over the whole file: a single 2015-00-26 keeps the train dates VARCHAR.
CSV_TO_PARQUET = "sample_size = -1"
DATE_RULE = "regexp_full_match({c}, '[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}') AND try_strptime({c}, '%Y-%m-%d') IS NOT NULL"
CHAMBER_ID = "CASE source WHEN 'italia' THEN 'italie' ELSE source END"  # the ontology names the Italian chamber


def record_id(italian_prefix: str) -> str:
    """A speech's key: its official id, or for Italy `<italian_prefix>-<row_index_raw>`."""
    return f"CASE WHEN corpus_role = 'italia' THEN '{italian_prefix}-' || row_index_raw ELSE CAST(id AS VARCHAR) END"


SPEECH_ID = record_id("italie")


def installed(package: str) -> str:
    """The installed version of a package, or why there is none: run_config records the environment, it needs none."""
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


def packages() -> list[str]:
    """The packages requirements.txt pins, in its order."""
    lines = REQUIREMENTS.read_text(encoding="utf-8").splitlines()
    return [line.split("==")[0].strip() for line in lines if line.strip() and not line.startswith("#")]


def record_config(con: Connection, config: RunConfig) -> pd.DataFrame:
    """run_config: the configuration, the interpreter and the package versions of this build."""
    rows = {
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        **{f"package.{p}": installed(p) for p in packages()},
        **{f"config.{k}": v for k, v in config.items().items()},
    }
    write(con, "run_config", pd.DataFrame(rows.items(), columns=["key", "value"]))
    return con.execute("SELECT * FROM run_config").df()


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hash_inputs(con: Connection) -> pd.DataFrame:
    """input_file: every official input with its role, size and SHA-256; rows and columns are filled at load."""
    con.execute("""CREATE OR REPLACE TABLE input_file (dataset VARCHAR, role VARCHAR, bytes BIGINT, sha256 VARCHAR,
        rows BIGINT, n_columns INTEGER)""")
    rows = [(name, role, (ROOT / name).stat().st_size, sha256(ROOT / name)) for name, role in INPUTS.items()]
    con.executemany("INSERT INTO input_file VALUES (?, ?, ?, ?, NULL, NULL)", rows)
    return con.execute("SELECT * FROM input_file").df()


def parquet_copy(dataset: str) -> Path:
    return PARQUET / dataset.replace(".csv", ".parquet")


def csv_digests(con: Connection) -> dict[str, str]:
    """The SHA-256 of each speech CSV, as hash_inputs recorded it."""
    return dict(con.execute("SELECT dataset, sha256 FROM input_file").fetchall())


def parquet_files(con: Connection) -> list[WorkFile]:
    """parquet/<file>.parquet: each speech CSV with every column, row and text, typed by DuckDB as the team's copies."""
    sha = csv_digests(con)

    def file(dataset: str) -> WorkFile:
        path, select = parquet_copy(dataset), f"SELECT * FROM read_csv('{ROOT / dataset}', {CSV_TO_PARQUET})"
        tag = T.digest(f"{sha[dataset]}\n{CSV_TO_PARQUET}")
        return WorkFile(path, tag, lambda: copy_parquet(con, select, path, tag))

    return [file(d) for d in SPEECH]


def read_raw(con: Connection, dataset: str) -> pd.DataFrame:
    """Temp table raw: the CSV as text, in file order (rowid = zero-based record position), nothing read as NULL.

    Returns the sniffed columns, one row per column.
    """
    path = ROOT / dataset
    con.execute(f"""CREATE OR REPLACE TEMP TABLE raw AS SELECT * FROM read_csv('{path}', all_varchar = true,
        header = true, nullstr = '{NEVER_NULL}', allow_quoted_nulls = false)""")
    sniffed = scalar(con, f"SELECT Columns FROM sniff_csv('{path}')")
    return pd.DataFrame(
        [(dataset, i, c["name"], c["type"]) for i, c in enumerate(sniffed)],
        columns=["dataset", "position", "column_name", "sniffed_type"],
    )


def parse_audit(con: Connection, dataset: str, columns: list[str], source: str) -> pd.DataFrame:
    """Missing and invalid values per column and source of the raw table; logs each invalid value to parse_failure."""
    stats = {
        "missing": lambda c: f"""count(*) FILTER (WHERE "{c}" = '')""",
        "invalid": lambda c: f"""count(*) FILTER (WHERE "{c}" <> '' AND TRY_CAST("{c}" AS DOUBLE) IS NULL)""",
    }
    query = (f"{source} AS source, count(*) AS n_rows", "FROM raw GROUP BY ALL")
    audit = column_profile(con, columns, stats, query, ["source", "n_rows", "column_name"])
    audit.insert(0, "dataset", dataset)
    for c in audit.loc[audit.invalid > 0, "column_name"].unique():
        con.execute(f"""INSERT INTO parse_failure SELECT '{dataset}', rowid, '{c}', "{c}" FROM raw
            WHERE "{c}" <> '' AND TRY_CAST("{c}" AS DOUBLE) IS NULL""")
    return audit[["dataset", "source", "column_name", "n_rows", "missing", "invalid"]]


def speech_select(dataset: str, role: str, cols: list[str], source: str, features: list[str]) -> str:
    """The raw table as speech_raw rows: identity first, features parsed as DOUBLE."""
    ident = "TRY_CAST(id AS BIGINT)" if "id" in cols else "NULL::BIGINT"
    casts = ", ".join(f'TRY_CAST("{f}" AS DOUBLE) AS "{f}"' for f in features)
    return f"""SELECT '{dataset}' AS dataset, rowid AS row_index_raw, '{dataset}:' || rowid AS record_key,
        {ident} AS id, {source} AS source, '{role}' AS corpus_role, clean_text, date AS date_raw, {casts}
        FROM raw ORDER BY rowid"""


def load_inputs(con: Connection) -> pd.DataFrame:
    """speech_raw: one row per CSV record of train, test and Italy; input_column, audit_parse and parse_failure."""
    con.execute("""CREATE TABLE parse_failure (dataset VARCHAR, row_index_raw BIGINT, column_name VARCHAR,
        raw_value VARCHAR)""")
    columns, audits, features = [], [], []
    for i, (dataset, role) in enumerate(SPEECH.items()):
        sniffed = read_raw(con, dataset)
        cols = list(sniffed.column_name)
        own = [c for c in cols if c not in IDENTITY]
        features = features or own
        assert set(own) == set(features), f"{dataset}: feature columns differ from the train file"
        source = "source" if "source" in cols else "'italia'"
        head = "INSERT INTO speech_raw BY NAME" if i else "CREATE TABLE speech_raw AS"
        con.execute(f"{head} {speech_select(dataset, role, cols, source, features)}")
        audits.append(parse_audit(con, dataset, [c for c in cols if c not in ("clean_text", "source", "date")], source))
        columns.append(sniffed)
        con.execute(f"""UPDATE input_file SET rows = (SELECT count(*) FROM raw), n_columns = {len(cols)}
            WHERE dataset = '{dataset}'""")
        con.execute("DROP TABLE raw")
    write(con, "input_column", pd.concat(columns, ignore_index=True))
    write(con, "_audit", pd.concat(audits, ignore_index=True))
    con.execute("""CREATE TABLE audit_parse AS SELECT dataset, source, column_name, n_rows::BIGINT AS n_rows,
        missing::BIGINT AS missing, invalid::BIGINT AS invalid FROM _audit""")
    con.execute("DROP TABLE _audit")
    for dataset in (TEMPLATE.name, "sample_x_test.csv"):
        con.execute(f"""UPDATE input_file SET rows = (SELECT count(*) FROM read_csv('{ROOT / dataset}')),
            n_columns = (SELECT count(*) FROM (DESCRIBE SELECT * FROM read_csv('{ROOT / dataset}')))
            WHERE dataset = '{dataset}'""")
    return con.execute("""SELECT dataset, source, corpus_role, count(*) AS n_rows, count(id) AS with_id,
        min(row_index_raw) AS first_index, max(row_index_raw) AS last_index
        FROM speech_raw GROUP BY ALL ORDER BY dataset, source""").df()


def load_template(con: Connection) -> None:
    """Temp table template: the ids of y_test_zero.csv, rowid their zero-based position."""
    con.execute(f"CREATE OR REPLACE TEMP TABLE template AS SELECT id FROM read_csv('{TEMPLATE}')")


def identity_checks(con: Connection) -> pd.DataFrame:
    """Keys unique, IDs unique and disjoint, test order equal to the template, parquet copies in the same order."""
    load_template(con)
    checks = {
        "record_key unique": "SELECT count(*) = count(DISTINCT record_key) FROM speech_raw",
        "train and test ids unique": "SELECT count(id) = count(DISTINCT id) FROM speech_raw",
        "train ids equal their raw position": """SELECT bool_and(id = row_index_raw) FROM speech_raw
            WHERE corpus_role = 'train'""",
        "test ids and order equal y_test_zero.csv": """SELECT count(*) = (SELECT count(*) FROM template)
            AND bool_and(t.id = s.id) FROM speech_raw s JOIN (SELECT rowid AS position, id FROM template) t
            ON t.position = s.row_index_raw WHERE s.corpus_role = 'test'""",
    }
    for dataset in SPEECH:
        checks[f"parquet copy of {dataset} in CSV order"] = f"""SELECT count(*) = (SELECT count(*) FROM speech_raw
            WHERE dataset = '{dataset}') AND bool_and(p.clean_text = s.clean_text) FROM speech_raw s
            JOIN read_parquet('{parquet_copy(dataset)}', file_row_number = true) p
            ON p.file_row_number = s.row_index_raw WHERE s.dataset = '{dataset}'"""
    return verify(con, checks)


def bound_violation(column: str, bounds: Bounds) -> str:
    """SQL condition of a value outside the dictionary's bounds; false when the unit states none."""
    lo, hi = bounds
    sides = [f'"{column}" < {lo}' if lo is not None else "", f'"{column}" > {hi}' if hi is not None else ""]
    return " OR ".join(s for s in sides if s) or "false"


def audit_numeric(con: Connection, features: list[str], bounds: dict[str, Bounds]) -> pd.DataFrame:
    """audit_column: per dataset, source and feature the infinities, NaN, minimum, maximum and bound violations."""
    stats = {
        "infinite": lambda c: f'count(*) FILTER (WHERE isinf("{c}"))',
        "nan": lambda c: f'count(*) FILTER (WHERE isnan("{c}"))',
        "min": lambda c: f'min("{c}")',
        "max": lambda c: f'max("{c}")',
        "out_of_bounds": lambda c: f"count(*) FILTER (WHERE {bound_violation(c, bounds.get(c, Bounds()))})",
    }
    query = ("dataset, source", "FROM speech_raw GROUP BY ALL")
    write(con, "_stats", column_profile(con, features, stats, query, ["dataset", "source", "column_name"]))
    con.execute("""CREATE OR REPLACE TABLE audit_column AS SELECT s.dataset, s.source, s.column_name, p.n_rows,
        p.missing, p.invalid, s.infinite::BIGINT AS infinite, s.nan::BIGINT AS nan, s.min, s.max,
        s.out_of_bounds::BIGINT AS out_of_bounds, s.min = s.max AS constant
        FROM _stats s JOIN audit_parse p USING (dataset, source, column_name)""")
    con.execute("DROP TABLE _stats")
    return con.execute("""SELECT dataset, source, count(*) AS features, sum(missing)::BIGINT AS missing,
        sum(invalid)::BIGINT AS invalid, sum(infinite)::BIGINT AS infinite, sum(nan)::BIGINT AS nan,
        sum(out_of_bounds)::BIGINT AS out_of_bounds,
        string_agg(column_name, ', ' ORDER BY column_name) FILTER (WHERE constant) AS constant_columns
        FROM audit_column GROUP BY ALL ORDER BY ALL""").df()


def audit_text(con: Connection) -> pd.DataFrame:
    """Per dataset: empty texts, texts with no letter, URL candidates, duplicate IDs and repeated raw texts."""
    df = con.execute("SELECT dataset, clean_text FROM speech_raw").df()
    df["empty_text"] = df.clean_text.str.strip() == ""
    df["no_letters"] = ~df.clean_text.str.contains(T.LETTER, regex=True)
    df["url_candidates"] = df.clean_text.str.contains(T.URL, regex=True)
    out = df.groupby("dataset")[["empty_text", "no_letters", "url_candidates"]].sum()
    dup = con.execute("""SELECT dataset, count(id) - count(DISTINCT id) AS duplicate_ids,
        count(*) - count(DISTINCT clean_text) AS repeated_text_excess FROM speech_raw GROUP BY dataset""").df()
    return out.join(dup.set_index("dataset")).reset_index()


def parse_dates(con: Connection) -> pd.DataFrame:
    """speech_date: date_parsed only for an exact YYYY-MM-DD calendar day; missing and invalid kept apart."""
    ok = DATE_RULE.format(c="date_raw")
    con.execute(f"""CREATE OR REPLACE TABLE speech_date AS SELECT record_key,
        CASE WHEN {ok} THEN strptime(date_raw, '%Y-%m-%d')::DATE END AS date_parsed,
        trim(date_raw) = '' AS date_missing, trim(date_raw) <> '' AND NOT ({ok}) AS date_invalid FROM speech_raw""")
    return con.execute("""SELECT dataset, count(*) AS n_rows, count(date_parsed) AS parsed,
        count(*) FILTER (WHERE date_missing) AS missing, count(*) FILTER (WHERE date_invalid) AS invalid,
        min(date_parsed) AS first_date, max(date_parsed) AS last_date
        FROM speech_raw JOIN speech_date USING (record_key) GROUP BY dataset ORDER BY dataset""").df()


DATE_CASES = {
    "2015-00-26": False,
    "2015-02-30": False,
    "2015-2-3": False,
    "2016-02-29": True,
    "2015-02-28": True,
    "": False,
    "2015-02-28 ": False,
}


def date_rule_cases(con: Connection) -> pd.DataFrame:
    """The date rule on hand-written cases, through the same SQL as speech_date."""
    rule = f"SELECT {DATE_RULE.format(c='?')}"
    rows = [(s, expect, bool(scalar(con, rule, [s, s]))) for s, expect in DATE_CASES.items()]
    out = pd.DataFrame(rows, columns=["date_raw", "expected_valid", "valid"])
    assert (out.expected_valid == out.valid).all(), out
    return out


REFERENCE = {  # skill « parliament-preprocessing »: the inspected raw release, (train, test, italia)
    "rows": (869896, 372812, 438394),
    "supplied_numeric_features": (214, 214, 214),
    "missing_dates": (0, 0, 226),
    "invalid_dates": (3, 3, 0),
    "video_notices": (1791, 7, 0),
    "zero_nrc_matches": (6597, 1798, 3307),
    "empty_text": (0, 0, 0),
    "no_letters": (49, 22, 5),
    "url_candidates": (93, 45, 37),
    "encoding_repairs": (14, 7, 0),
    "repeated_text_excess": (168571, 65149, 135297),
}


def compare_reference(observed: dict[str, pd.Series | dict[str, int]]) -> pd.DataFrame:
    """Observed counts next to the reference release, one row per check and dataset."""
    rows = [
        (check, dataset, int(values[dataset]), ref, int(values[dataset]) == ref)
        for check, values in observed.items()
        for dataset, ref in zip(SPEECH, REFERENCE[check])
    ]
    return pd.DataFrame(rows, columns=["check", "dataset", "observed", "reference", "equal"])
