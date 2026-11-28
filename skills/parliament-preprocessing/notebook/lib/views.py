"""The views of clean.duckdb and the final checks of 01_clean_data.ipynb."""

from typing import NamedTuple

import numpy as np
import pandas as pd

from . import features, inputs
from . import text_rules as T
from .config import ANALYSIS_WINDOW, RESEARCH, ROOT, SPEECH, TEMPLATE
from .db import Connection, passed, scalar, sql_list

IDENTITY = ("dataset", "row_index_raw", "record_key", "id", "source", "corpus_role", "clean_text", "date_raw")
EXCLUDED_PROCEDURAL = ("chair_procedural", "formula_opinion")
STEP_TABLES = (
    "speech_date",
    "speech_text",
    "speech_speaker",
    "speech_spoken",
    "speech_video",
    "speech_procedural",
    "speech_key",
    "theme_assignment",
    "speech_split",
)


class Reason(NamedTuple):
    """A quarantine reason; `condition` reads the same columns in its step table and in speech_full."""

    name: str
    table: str
    condition: str
    excludes_analysis_v1: bool
    excludes_sensitivity: bool


QUARANTINE = (
    Reason("date_missing", "speech_date", "date_missing", True, True),
    Reason("date_invalid", "speech_date", "date_invalid", True, True),
    Reason("video_placeholder", "speech_video", "is_video_placeholder", True, True),
    Reason("procedural", "speech_procedural", f"procedural_category IN {sql_list(EXCLUDED_PROCEDURAL)}", True, False),
    Reason("blank", "speech_text", "is_blank", True, True),
    Reason("stage_only", "speech_spoken", "stage_only", True, True),
    Reason(
        "encoding",
        "speech_text",
        "unresolved_mojibake OR has_replacement_character OR has_control_character",
        False,
        False,
    ),
    Reason("no_letters", "speech_text", "has_no_letters", False, False),
)


class View(NamedTuple):
    name: str
    rows: str  # SQL condition on speech_full
    model: bool = False  # the model select list, features masked, instead of every column
    order: str = ""


def kept(sensitivity: bool) -> str:
    """Research rows of the analysis window that no reason excludes from the analysis (or sensitivity) view."""
    excluded = [r.condition for r in QUARANTINE if (r.excludes_sensitivity if sensitivity else r.excludes_analysis_v1)]
    return " AND ".join([RESEARCH, "in_analysis_window", *(f"NOT ({c})" for c in excluded)])


ANALYSIS = (View("analysis_v1", kept(sensitivity=False)), View("analysis_v1_sensitivity", kept(sensitivity=True)))
MODEL = (
    View("model_fit", "corpus_role = 'train' AND split = 'fit'", model=True),
    View("model_dev", "corpus_role = 'train' AND split = 'dev'", model=True),
    View("model_dev_unseen", "corpus_role = 'train' AND split = 'dev' AND dev_unseen", model=True),
    View("model_test", "corpus_role = 'test'", model=True, order="row_index_raw"),
)
HOLDOUT = View("holdout_time", "split = 'holdout_time'")
COUNTED = ("speech_full", *(v.name for v in ANALYSIS), "quarantine", *(v.name for v in (*MODEL, HOLDOUT)))
NONE_FOUND = {  # check: SQL counting the rows that would break it
    "analysis_v1 dates in window": f"""SELECT count(*) FROM analysis_v1
        WHERE NOT ({ANALYSIS_WINDOW.contains("date_parsed")}) OR date_parsed IS NULL""",
    "analysis_v1: no placeholder, procedural, blank or stage-only row": f"""SELECT count(*) FROM analysis_v1
        WHERE is_video_placeholder OR is_blank OR stage_only OR procedural_category IN {sql_list(EXCLUDED_PROCEDURAL)}""",
    "analysis views read fit and holdout_time rows only": f"""SELECT count(*) FROM analysis_v1_sensitivity
        WHERE NOT ({RESEARCH})""",
    "no holdout_time row in model_fit, model_dev or model_test": """SELECT count(*) FROM (SELECT split FROM model_fit
        UNION ALL SELECT split FROM model_dev UNION ALL SELECT split FROM model_test) WHERE split = 'holdout_time'""",
}
MANIFEST_NONE_FOUND = {
    "Italy-unsupported features absent from the pooled list": f"""SELECT count(*) FROM feature_manifest
        WHERE in_pooled_comparison AND column_name IN {sql_list(features.ITALY_UNSUPPORTED)}""",
    "no undelivered feature column in speech_full": """SELECT count(*) FROM (DESCRIBE speech_full)
        WHERE column_name IN (SELECT column_name FROM feature_manifest WHERE NOT delivered)""",
}


def create_speech_full(con: Connection) -> None:
    """speech_full: every record with every step's columns, NRC observed scores and the raw features."""
    raw = con.execute("SELECT column_name FROM (DESCRIBE speech_raw)").df().column_name
    observed = ", ".join(f"{sql} AS {name}" for name, sql in features.OBSERVED.items())
    con.execute(f"""CREATE OR REPLACE VIEW speech_full AS SELECT
        r.dataset, r.row_index_raw, r.record_key, r.id, r.source, r.corpus_role, sl.split, sl.dev_unseen,
        r.date_raw, d.date_parsed, d.date_missing, d.date_invalid,
        {ANALYSIS_WINDOW.contains("d.date_parsed")} AS in_analysis_window,
        r.clean_text, t.text_for_model, sp.text_body, s.text_spoken,
        sp.speaker_prefix, sp.is_presiding_officer, s.n_stage_markers, s.stage_only, v.is_video_placeholder,
        p.procedural_category, p.procedural_rule_id, p.procedural_candidate,
        t.* EXCLUDE (record_key, text_for_model), k.* EXCLUDE (record_key), th.* EXCLUDE (record_key),
        {features.NO_HITS} AS nrc_no_hits, {observed},
        {", ".join(f'r."{c}"' for c in raw if c not in IDENTITY)}
        FROM speech_raw r JOIN speech_date d USING (record_key) JOIN speech_text t USING (record_key)
        JOIN speech_speaker sp USING (record_key) JOIN speech_spoken s USING (record_key)
        JOIN speech_video v USING (record_key) JOIN speech_procedural p USING (record_key)
        JOIN speech_key k USING (record_key) JOIN theme_assignment th USING (record_key)
        JOIN speech_split sl USING (record_key)""")


def create_views(con: Connection) -> list[str]:
    """speech_full, the analysis views, quarantine, the model views and holdout_time, all as views."""
    create_speech_full(con)
    reasons = " UNION ALL ".join(
        f"SELECT record_key, '{r.name}' AS reason, {r.excludes_analysis_v1} AS excluded_from_analysis_v1, "
        f"{r.excludes_sensitivity} AS excluded_from_sensitivity FROM {r.table} WHERE {r.condition}"
        for r in QUARANTINE
    )
    con.execute(f"""CREATE OR REPLACE VIEW quarantine AS SELECT q.record_key, r.dataset, r.row_index_raw, r.id, r.source,
        r.corpus_role, q.reason, q.excluded_from_analysis_v1, q.excluded_from_sensitivity
        FROM ({reasons}) q JOIN speech_raw r USING (record_key)""")
    model = ", ".join(features.model_columns(con))
    for v in (*ANALYSIS, *MODEL, HOLDOUT):
        order = f" ORDER BY {v.order}" if v.order else ""
        con.execute(f"""CREATE OR REPLACE VIEW {v.name} AS SELECT {model if v.model else "*"} FROM speech_full
            WHERE {v.rows}{order}""")
    return list(
        con.execute("SELECT view_name FROM duckdb_views() WHERE NOT internal ORDER BY view_name").df().view_name
    )


def view_counts(con: Connection) -> pd.DataFrame:
    """Records of each view per chamber; holdout_time is only counted."""
    parts = [
        f"SELECT '{n}' AS view_name, source, count(DISTINCT record_key) AS n FROM {n} GROUP BY source" for n in COUNTED
    ]
    df = con.execute(" UNION ALL ".join(parts)).df().pivot(index="view_name", columns="source", values="n")
    df = df.reindex(list(COUNTED)).fillna(0).astype(int)
    df["total"] = df.sum(axis=1)
    return df


def quarantine_counts(con: Connection) -> pd.DataFrame:
    """Records per reason and dataset, then the union of the reasons that exclude a record from analysis_v1."""
    per = (
        con.execute("SELECT reason, dataset, count(*) AS n FROM quarantine GROUP BY ALL")
        .df()
        .pivot(index="reason", columns="dataset", values="n")
        .reindex([r.name for r in QUARANTINE])
        .fillna(0)
        .astype(int)
    )
    union = con.execute("""SELECT dataset, count(DISTINCT record_key) AS n FROM quarantine
        WHERE excluded_from_analysis_v1 GROUP BY dataset""").df()
    union = union.set_index("dataset").n.rename("union excluded from analysis_v1")
    return pd.concat([per, union.to_frame().T]).fillna(0).astype(int)


def mask_violations(con: Connection, view: str) -> tuple[int, int]:
    """Cells breaking the NRC masks in a model view, and the number of masked features.

    A cell breaks them when masked off a no-hit row, left unmasked on one, or NULL in an unmasked feature.
    """
    m = con.execute("SELECT column_name, mask_rule FROM feature_manifest WHERE role = 'feature' AND in_model_view").df()
    masked, others = m.column_name[m.mask_rule.notna()], m.column_name[m.mask_rule.isna()]
    terms = [f'count(*) FILTER (WHERE ("{c}" IS NULL) <> nrc_no_hits)' for c in masked]
    terms += [f'count(*) FILTER (WHERE "{c}" IS NULL)' for c in others]
    return int(scalar(con, f"SELECT {' + '.join(terms)} FROM {view}")), len(masked)


def record_checks(con: Connection) -> list[tuple[str, bool, str]]:
    """Inputs unchanged, every CSV record in speech_full, one row per record in every step table, the test order."""
    rows = [
        (f"{d} unchanged", inputs.sha256(ROOT / d) == sha, sha[:12])
        for d, sha in con.execute("SELECT dataset, sha256 FROM input_file ORDER BY dataset").fetchall()
    ]
    for d in SPEECH:
        n_csv = scalar(con, f"SELECT count(*) FROM read_csv('{ROOT / d}', all_varchar = true)")
        n_full = scalar(con, f"SELECT count(*) FROM speech_full WHERE dataset = '{d}'")
        rows.append((f"{d}: speech_full rows = CSV records", n_full == n_csv, f"{n_full} / {n_csv}"))
    n_raw = scalar(con, "SELECT count(*) FROM speech_raw")
    for t in STEP_TABLES:
        n, keys = con.execute(f"SELECT count(*), count(DISTINCT record_key) FROM {t}").fetchone()
        rows.append((f"{t}: one row per record", n == keys == n_raw, str(n)))
    test = con.execute("SELECT id FROM model_test").df().id.to_numpy()
    template = con.execute(f"SELECT id FROM read_csv('{TEMPLATE}')").df().id.to_numpy()
    rows.append(("model_test ids and order = y_test_zero.csv", np.array_equal(test, template), f"{len(test)} ids"))
    return rows


def final_checks(con: Connection) -> pd.DataFrame:
    """Every promise of the notebook, checked on the final database; raises if one fails."""
    rows = record_checks(con)
    rows += [(name, scalar(con, sql) == 0, "") for name, sql in NONE_FOUND.items()]
    placeholder_mismatch = scalar(
        con,
        """SELECT count(*) FROM speech_procedural JOIN speech_video USING (record_key)
        WHERE (procedural_category = 'placeholder') <> is_video_placeholder""",
    )
    placeholders = scalar(con, "SELECT count(*) FROM speech_video WHERE is_video_placeholder")
    rows.append(("procedural placeholder = video placeholder", placeholder_mismatch == 0, str(placeholders)))
    texts = con.execute("SELECT text_for_model FROM speech_text").df().text_for_model
    rows.append(("repairs idempotent on every row", all(T.normalize(t)[0] == t for t in texts), f"{len(texts)} rows"))
    for v in MODEL:
        violations, n_masked = mask_violations(con, v.name)
        rows.append((f"{v.name}: NRC masks exactly on no-hit rows", violations == 0, f"{n_masked} masked"))
    disjoint = scalar(
        con,
        """SELECT count(*) = count(DISTINCT record_key) AND bool_and(split IN ('fit', 'dev',
        'holdout_time')) FROM speech_split JOIN speech_raw USING (record_key) WHERE corpus_role = 'train'""",
    )
    unseen_off_dev = scalar(con, "SELECT count(*) FROM speech_split WHERE dev_unseen AND split <> 'dev'")
    rows.append(("train splits disjoint and complete", bool(disjoint) and unseen_off_dev == 0, ""))
    rows += [(name, scalar(con, sql) == 0, "") for name, sql in MANIFEST_NONE_FOUND.items()]
    return passed(pd.DataFrame(rows, columns=["check", "passed", "detail"]))
