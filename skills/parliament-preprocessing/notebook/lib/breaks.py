"""Record breaks: monthly change points of each chamber's stage-cue rates, and the style periods they bound.

A series is one chamber and one marker type: markers per month over the month's speeches. Binary segmentation splits
it where a two-rate Poisson model beats one rate by PENALTY in log-likelihood, each side MIN_MONTHS long, the rates
RATIO apart and the higher side carrying MIN_MARKERS markers; every accepted split is a break.
"""

from datetime import timedelta

import numpy as np
import pandas as pd

from .db import Connection

MIN_TOTAL = 100  # markers a series needs over the whole record to be read
MIN_MONTHS = 6
RATIO = 3.0
MIN_MARKERS = 30
PENALTY = 50.0
MERGE_DAYS = 92
PREFIX_MARKER = "Préfixe d'orateur"
MONTHS = (
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
)


def series(con: Connection, where: str) -> pd.DataFrame:
    """Per chamber, marker type and month of the speeches meeting `where`: speeches and markers, months without one at zero."""
    return con.execute(f"""WITH r AS (SELECT record_key, chamber_id, date_trunc('month', spoken_date)::DATE AS month,
            speaker_prefix IS NOT NULL AS prefixed FROM speech WHERE spoken_date IS NOT NULL AND {where}),
        n AS (SELECT chamber_id, month, count(*) AS n_rows FROM r GROUP BY ALL),
        m AS (SELECT r.chamber_id, r.month, d.marker_type, count(*) AS markers FROM stage_direction d JOIN r USING (record_key)
              GROUP BY ALL
              UNION ALL SELECT chamber_id, month, '{PREFIX_MARKER.replace("'", "''")}', count(*) FROM r WHERE prefixed GROUP BY ALL),
        kinds AS (SELECT chamber_id, marker_type FROM m GROUP BY ALL HAVING sum(markers) >= {MIN_TOTAL})
        SELECT n.chamber_id, k.marker_type, n.month, n.n_rows, coalesce(m.markers, 0) AS markers
        FROM n JOIN kinds k USING (chamber_id) LEFT JOIN m USING (chamber_id, marker_type, month)
        ORDER BY ALL""").df()


def _xlogx(m: np.ndarray, n: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(m > 0, m * np.log(m / n), 0.0)


def _split(m: np.ndarray, n: np.ndarray) -> int | None:
    """The best accepted split index of one segment, or None."""
    t = np.arange(MIN_MONTHS, len(m) - MIN_MONTHS + 1)
    if not len(t):
        return None
    cm, cn = np.concatenate([[0], np.cumsum(m)]), np.concatenate([[0], np.cumsum(n)])
    m1, n1, m2, n2 = cm[t], cn[t], cm[-1] - cm[t], cn[-1] - cn[t]
    llr = _xlogx(m1, n1) + _xlogx(m2, n2) - _xlogx(np.array([cm[-1]]), np.array([cn[-1]]))
    r1, r2 = m1 / n1, m2 / n2
    ratio = np.maximum(r1, r2) / np.maximum(np.minimum(r1, r2), 1e-12)
    high = np.where(r1 > r2, m1, m2)
    ok = (llr > PENALTY) & (ratio >= RATIO) & (high >= MIN_MARKERS)
    return int(t[np.argmax(np.where(ok, llr, -np.inf))]) if ok.any() else None


def change_points(m: np.ndarray, n: np.ndarray) -> list[int]:
    """Binary segmentation: the sorted indices where a new rate starts."""
    found, todo = [], [(0, len(m))]
    while todo:
        lo, hi = todo.pop()
        t = _split(m[lo:hi], n[lo:hi])
        if t is not None:
            found.append(lo + t)
            todo += [(lo, lo + t), (lo + t, hi)]
    return sorted(found)


def detect(con: Connection, where: str) -> pd.DataFrame:
    """record_break: one row per change point found, with the rates of the segments it separates."""
    names = dict(con.execute("SELECT chamber_id, chamber_name FROM chamber").fetchall())
    rows = []
    for (chamber, kind), g in series(con, where).groupby(["chamber_id", "marker_type"]):
        m, n, months = g.markers.to_numpy(float), g.n_rows.to_numpy(float), list(g.month)
        cuts = change_points(m, n)
        bounds = [0, *cuts, len(m)]
        for i, t in enumerate(cuts, 1):
            before, after = slice(bounds[i - 1], t), slice(t, bounds[i + 1])
            r1, r2 = 1000 * m[before].sum() / n[before].sum(), 1000 * m[after].sum() / n[after].sum()
            day = pd.Timestamp(months[t]).date()
            slug = kind.lower().replace(" ", "-").replace("'", "-")
            rows.append(
                (
                    f"{chamber}-{slug}-{day:%Y-%m}",
                    f"{kind}, {names[chamber]} : rupture en {MONTHS[day.month - 1]} {day.year}",
                    day,
                    kind,
                    "Non établie",
                    note(r1, r2, months, before, after),
                    chamber,
                    round(r1, 2),
                    round(r2, 2),
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "break_id",
            "break_label",
            "break_date",
            "marker_type",
            "break_origin",
            "rows_check_note",
            "chamber_id",
            "rate_before_per_1000",
            "rate_after_per_1000",
        ],
    )


def note(r1: float, r2: float, months: list[pd.Timestamp], before: slice, after: slice) -> str:
    """The break's French note: the rates on each side, the rule that found it, and that it proves no cause."""

    def span(s: slice) -> str:
        return f"{pd.Timestamp(months[s.start]):%Y-%m} à {pd.Timestamp(months[s.stop - 1]):%Y-%m}"

    return (
        f"Mentions pour 1 000 lignes : {r1:.1f} de {span(before)}, {r2:.1f} de {span(after)}. Rupture mensuelle "
        f"d'un taux de Poisson (segmentation binaire, au moins {MIN_MONTHS} mois de chaque côté, taux au moins "
        f"{RATIO:g} fois différents). Cela n'établit pas la cause."
    )


def periods(con: Connection, found: pd.DataFrame, where: str) -> pd.DataFrame:
    """record_style_period: per chamber, the spans between its breaks over the speeches meeting `where`.

    Breaks under MERGE_DAYS apart open one period together.
    """
    span = con.execute(f"""SELECT chamber_id, chamber_name, min(spoken_date) AS first, max(spoken_date) AS last
        FROM speech JOIN chamber USING (chamber_id) WHERE spoken_date IS NOT NULL AND {where}
        GROUP BY ALL ORDER BY chamber_id""").df()
    rows = []
    for c in span.itertuples():
        mine = found[found.chamber_id == c.chamber_id]
        starts, notes = [pd.Timestamp(c.first)], ["Début de la couverture du corpus."]
        for d, g in mine.groupby(pd.to_datetime(mine.break_date)):
            if len(starts) > 1 and (d - starts[-1]).days < MERGE_DAYS:
                notes[-1] = notes[-1][:-1] + ", " + ", ".join(g.marker_type) + "."
                continue
            starts.append(d)
            notes.append("Ouverte par une rupture : " + ", ".join(g.marker_type) + ".")
        ends = [s - timedelta(days=1) for s in starts[1:]] + [pd.Timestamp(c.last)]
        for s, e, text in zip(starts, ends, notes):
            rows.append(
                (
                    f"{c.chamber_id}-{s:%Y-%m}",
                    f"{c.chamber_name} : du {s:%Y-%m-%d} au {e:%Y-%m-%d}",
                    s.date(),
                    e.date(),
                    text,
                    c.chamber_id,
                )
            )
    return pd.DataFrame(
        rows, columns=["style_period_id", "style_period_label", "start_date", "end_date", "style_note", "chamber_id"]
    )
