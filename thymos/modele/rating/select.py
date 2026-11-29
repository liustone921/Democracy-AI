"""Select the 300-speech human rating set (stratified) and write sample.csv + rate.html (self-contained).
Run: /Users/magloireguillet/Code/Democracy-AI/.venv/bin/python -I select.py
Strata per chamber (75 each): chair_procedural 12, reaction/formula_opinion 8 (Commons/Congress have few: topped up from substantive),
substantive by length 1-30 words 15, 31-120 words 22, 121-400 words 18. Speeches over 400 words are excluded (reading time).
Order is shuffled with a fixed seed so that the first 100 items, rated by all three raters, are a random part of every stratum.
"""
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = Path("/Users/magloireguillet/Downloads/hackathon/eda-v2/cache")
SEED = 2026
con = duckdb.connect()
df = con.execute(f"""SELECT t.id::BIGINT id, t.source, t.clean_text, t.n_words, g.category
    FROM '{CACHE}/test.parquet' t JOIN '{CACHE}/test_tags.parquet' g USING (id) WHERE t.n_words BETWEEN 1 AND 400""").df()
df["stratum"] = np.select(
    [df.category == "chair_procedural", df.category.isin(["reaction", "formula_opinion"]),
     df.n_words <= 30, df.n_words <= 120], ["chair", "reaction_formula", "subst_1-30", "subst_31-120"], "subst_121-400")
df.loc[df.category.eq("placeholder"), "stratum"] = "skip"
QUOTA = {"chair": 12, "reaction_formula": 8, "subst_1-30": 15, "subst_31-120": 22, "subst_121-400": 18}
rng = np.random.default_rng(SEED)
parts = []
for src, g in df.groupby("source"):
    short = 0
    for st, q in QUOTA.items():
        pool = g[g.stratum == st]
        k = min(q, len(pool)); short += q - k
        parts.append(pool.sample(k, random_state=int(rng.integers(1e9))))
    if short:  # top up from mid-length substantive
        pool = g[(g.stratum == "subst_31-120") & ~g.id.isin(pd.concat(parts).id)]
        parts.append(pool.sample(short, random_state=int(rng.integers(1e9))))
s = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
s["order"] = np.arange(1, len(s) + 1)
s[["order", "id", "source", "category", "stratum", "n_words"]].to_csv(HERE / "sample.csv", index=False)
items = [{"o": int(r.order), "id": str(r.id), "src": r.source, "t": r.clean_text} for r in s.itertuples()]
html = (HERE / "rate_template.html").read_text().replace("/*ITEMS*/[]", json.dumps(items, ensure_ascii=False))
(HERE / "rate.html").write_text(html)
print(s.groupby(["source", "stratum"]).size().unstack(fill_value=0), len(s))
