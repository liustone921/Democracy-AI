"""The DuckDB helpers every step shares: the connection, frame writes, scalar reads, SQL lists, checks, profiles."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import duckdb
import pandas as pd

Connection = duckdb.DuckDBPyConnection


def connect(path: Path, rebuild: bool) -> Connection:
    """The output database; `rebuild` deletes it first so that everything in it comes from this run."""
    if rebuild:
        for p in (path, path.with_name(path.name + ".wal")):
            p.unlink(missing_ok=True)
    con = duckdb.connect(str(path))
    con.execute("SET preserve_insertion_order = true; SET enable_progress_bar = false")
    return con


def write(con: Connection, table: str, df: pd.DataFrame) -> None:
    """Replaces `table` with the frame."""
    con.register("_frame", df)
    con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM _frame")
    con.unregister("_frame")


def scalar(con: Connection, sql: str, params: Sequence[object] = ()) -> object:
    """The first value of the first row."""
    return con.execute(sql, params).fetchone()[0]


def sql_strings(values: Iterable[str]) -> str:
    """String literals separated by commas: 'a', 'b'."""
    return ", ".join(f"'{v}'" for v in values)


def sql_list(values: Iterable[str]) -> str:
    """A SQL list of string literals, for IN: ('a', 'b')."""
    return f"({sql_strings(values)})"


def passed(checks: pd.DataFrame) -> pd.DataFrame:
    """The checks frame, once every row passed; raises with the failing rows otherwise."""
    assert checks.passed.all(), checks[~checks.passed]
    return checks


def verify(con: Connection, checks: Mapping[str, str]) -> pd.DataFrame:
    """Runs named SQL checks, each returning one boolean; raises if one fails."""
    rows = [(name, bool(scalar(con, sql))) for name, sql in checks.items()]
    return passed(pd.DataFrame(rows, columns=["check", "passed"]))


def column_profile(
    con: Connection,
    columns: Sequence[str],
    stats: Mapping[str, Callable[[str], str]],
    query: tuple[str, str],
    index: Sequence[str],
) -> pd.DataFrame:
    """One row per `index` value, one column per statistic; `stats` maps a name to the SQL aggregate of a column.

    `query` is the select list before the aggregates and the clauses after them (FROM, WHERE, GROUP BY); `index`
    names its key columns and `column_name`, in the order the rows sort by.
    """
    keys, rest = query
    aggregates = ", ".join(f'{agg(c)} AS "{c}|{kind}"' for c in columns for kind, agg in stats.items())
    wide = con.execute(f"SELECT {keys}{', ' if keys else ''}{aggregates} {rest}").df()
    long = wide.melt(id_vars=[k for k in index if k != "column_name"], var_name="key", value_name="value")
    long[["column_name", "kind"]] = long.key.str.split("|", expand=True)
    return long.pivot_table(index=list(index), columns="kind", values="value").reset_index()
