"""Label-free diagnostics of every prediction file (INDIRECT evidence only: none of this measures accuracy).
Run: /Users/magloireguillet/Code/Democracy-AI/.venv/bin/python -I diagnostics.py   -> correlations.csv, diagnostics.json
1. correlation matrix per target, overall and per chamber
2. consensus: correlation of each file with the z-mean of the OTHER files (excluding v1/c1/c3, near copies of v3)
3. consistency on identical texts: within-text sd / overall sd for texts with >= 20 copies (0 is consistent)
4. mass points: percentile of each file's value for the most frequent formulaic texts
5. share of rows at the most frequent value (constant blocks)
"""
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V, A = "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"
D = Path("/Users/magloireguillet/Downloads")
FILES = {"v1": D / "human_ratings.csv", "v3": D / "human_ratings_v3.csv",
         "c1_v3_chairfill": D / "hackathon/audit-modele/candidates/c1_v3_chairfill.csv",
         "c2_probe_dawes": D / "hackathon/audit-modele/candidates/c2_probe_dawes.csv",
         **{p.stem: p for p in sorted((HERE / "components").glob("k*.csv")) if not p.stem.endswith("_10k")}}
INDEP = ["v3", "c2_probe_dawes", "k1_native_lexicon", "k2_intensity", "k3_distill"]  # k6/k7 scored against these too
MASS = ["Très bien !", "Eh oui !", "Défavorable.", "Will the Minister give way?", "Exactement !",
        "La parole est à M. le ministre délégué.", "Ah !", "Mais non !", "C'est faux !", "Favorable."]

tpl = pd.read_csv(D / "hackathon/y_test_zero.csv")
te = duckdb.connect().execute(f"""SELECT t.id::BIGINT id, t.source, t.clean_text, g.category
    FROM '{D}/hackathon/eda-v2/cache/test.parquet' t JOIN '{D}/hackathon/eda-v2/cache/test_tags.parquet' g USING (id)""").df()
te = te.set_index("id").loc[tpl.id].reset_index()
P = {}
for k, p in FILES.items():
    d = pd.read_csv(p); assert (d.id.values == tpl.id.values).all() and d[[V, A]].notna().all().all(), k
    P[k] = d
key = te.clean_text.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
cnt = key.map(key.value_counts())
R, corr_rows = {}, []
for t, col in (("V", V), ("A", A)):
    M = pd.DataFrame({k: d[col].values for k, d in P.items()})
    for scope, m in [("all", np.ones(len(M), bool))] + [(s, (te.source == s).values) for s in sorted(te.source.unique())]:
        C = M[m].corr()
        for a in C.index:
            for b in C.columns:
                corr_rows.append({"target": t, "scope": scope, "a": a, "b": b, "r": round(C.loc[a, b], 4)})
    Z = (M - M.mean()) / M.std()
    R[f"consensus_{t}"] = {k: round(float(np.corrcoef(Z[k], Z[[x for x in INDEP if x != k]].mean(axis=1))[0, 1]), 3) for k in M}
    R[f"consensus_by_chamber_{t}"] = {k: {s: round(float(np.corrcoef(Z[k][m], Z[[x for x in INDEP if x != k]][m].mean(axis=1))[0, 1]), 3)
                                          for s in sorted(te.source.unique()) for m in [(te.source == s).values]} for k in M}
    big = (cnt >= 20).values
    R[f"identical_text_sd_ratio_{t}"] = {k: round(float(M[k][big].groupby(key[big].values).std().mean() / M[k].std()), 4) for k in M}
    R[f"mass_point_percentile_{t}"] = {txt: {k: round(float((M[k] < M[k][key == txt.lower()].mean()).mean() * 100), 1) for k in M}
                                        for txt in MASS if (key == txt.lower()).any()}
    R[f"share_at_mode_{t}"] = {k: round(float(M[k].round(6).value_counts().iloc[0] / len(M)), 4) for k in M}
    R[f"chair_sd_over_total_sd_{t}"] = {k: round(float(M[k][(te.category == "chair_procedural").values].std() / M[k].std()), 3) for k in M}
pd.DataFrame(corr_rows).to_csv(HERE / "correlations.csv", index=False)
(HERE / "diagnostics.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
allc = pd.DataFrame(corr_rows)
for t in "VA":
    print(f"\n== {t} correlation matrix (all rows)")
    print(allc[(allc.target == t) & (allc.scope == "all")].pivot(index="a", columns="b", values="r").round(2).to_string())
for k in ("consensus_V", "consensus_A", "identical_text_sd_ratio_V", "identical_text_sd_ratio_A", "share_at_mode_V", "chair_sd_over_total_sd_V", "chair_sd_over_total_sd_A"):
    print(k, R[k])
print(json.dumps({k: v for k, v in R.items() if k.startswith("mass") or k.startswith("consensus_by")}, indent=0, ensure_ascii=False)[:6000])
