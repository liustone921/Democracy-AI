"""Judge every prediction file against the team's human ratings (rating/rate.html exports).

Run: /Users/magloireguillet/Code/Democracy-AI/.venv/bin/python -I evaluate.py rating/notes_*.csv [--write]
- inter-rater agreement: pairwise Pearson per target, and each rater vs the mean of the others (the human ceiling)
- each file (components/*.csv, v1, v3, audit candidates): Pearson, Spearman, CCC (concordance correlation) vs the mean rating
  rescaled to [0, 1] by (r - 1) / 8, overall and per chamber, with 2,000-draw bootstrap 90 % intervals
- paired bootstrap vs the default k4_v3_fixed: share of draws where the file beats it on Pearson
- --write: writes final/submission_rated.csv by the decision rule below and prints the choice (final/submission.csv is never touched)
Decision rule (fixed before seeing ratings; updated 13:05 before any rating exists): default k4_v3_fixed (also the fallback if nobody
rates). Candidates: k4_v3_fixed, k6_en_arousal, k7_blend, v3, k3_distill. Per target:
  1. overall (>= 60 rated items): the candidate with the highest Pearson on the mean rating wins if it beats k4 in >= 80 % of 2,000
     paired bootstrap draws; otherwise k4.
  2. per chamber, only for chambers with >= 25 rated items: same test on within-chamber Pearson against k4. The winner's rows for that
     chamber replace k4's, recalibrated to k4's mean and sd in that chamber (so between-chamber levels stay k4's). Chambers with < 25
     rated items keep the overall choice of step 1, also recalibrated to k4's chamber mean and sd when it is not k4.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
V, A = "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"
FILES = {"v1": Path("/Users/magloireguillet/Downloads/human_ratings.csv"), "v3": Path("/Users/magloireguillet/Downloads/human_ratings_v3.csv"),
         **{p.stem: p for p in sorted((Path("/Users/magloireguillet/Downloads/hackathon/audit-modele/candidates")).glob("c*.csv"))},
         **{p.stem: p for p in sorted((HERE / "components").glob("k*.csv")) if not p.stem.endswith("_10k")}}
BASE = "k4_v3_fixed"
CANDS = ["k4_v3_fixed", "k6_en_arousal", "k7_blend", "v3", "k3_distill"]
MIN_ALL, MIN_CH, WIN = 60, 25, 0.8
B, RNG = 2000, np.random.default_rng(0)


def ccc(x, y):
    mx, my = x.mean(), y.mean()
    return 2 * np.cov(x, y, bias=True)[0, 1] / (x.var() + y.var() + (mx - my) ** 2)


def metrics(p, y):
    return pearsonr(p, y)[0], spearmanr(p, y)[0], ccc(p, y)


def boot(p, y, idx):
    return np.array([pearsonr(p[i], y[i])[0] for i in idx])


def main(paths, write):
    r = pd.concat([pd.read_csv(p) for p in paths]); r["id"] = r.id.astype(np.int64)
    r = r.drop_duplicates(["id", "rater"], keep="last")
    print(f"{r.rater.nunique()} raters, {r.id.nunique()} items, {len(r)} ratings")
    sample = pd.read_csv(HERE / "rating" / "sample.csv")
    for t, col in (("valence", V), ("arousal", A)):
        w = r.pivot(index="id", columns="rater", values=t)
        print(f"\n== inter-rater, {t}")
        for i, a in enumerate(w.columns):
            for b in w.columns[i + 1:]:
                m = w[[a, b]].dropna()
                if len(m) > 5: print(f"  {a} vs {b}: Pearson {pearsonr(m[a], m[b])[0]:.3f} (n={len(m)})")
            others = w.drop(columns=a).mean(axis=1)
            m = pd.concat([w[a], others], axis=1).dropna()
            if len(m) > 5: print(f"  {a} vs mean of others: {pearsonr(m.iloc[:, 0], m.iloc[:, 1])[0]:.3f}")
    y = r.groupby("id")[["valence", "arousal"]].mean().sub(1).div(8)
    y = y.join(sample.set_index("id")[["source", "stratum"]])
    if len(y) < 60: print(f"\nonly {len(y)} rated items: results below are indicative, decision rule not applied")
    idx = [RNG.integers(0, len(y), len(y)) for _ in range(B)]
    preds = {k: pd.read_csv(p).set_index("id").loc[y.index] for k, p in FILES.items() if p.exists()}
    rows, choice = [], {}
    for t, col in (("valence", V), ("arousal", A)):
        yt = y[t].values
        b3 = boot(preds[BASE][col].values, yt, idx)
        for k, d in preds.items():
            p = d[col].values
            pr, sp, cc = metrics(p, yt); bk = boot(p, yt, idx)
            row = {"target": t, "file": k, "pearson": pr, "p_lo": np.quantile(bk, .05), "p_hi": np.quantile(bk, .95),
                   "spearman": sp, "ccc": cc, "beats_default": float((bk > b3).mean())}
            for s, g in y.groupby("source"):
                m = y.index.isin(g.index)
                row[f"pearson_{s}"] = pearsonr(p[m], yt[m])[0] if m.sum() > 5 else np.nan
            rows.append(row)
        res = pd.DataFrame([x for x in rows if x["target"] == t and x["file"] in CANDS]).sort_values("pearson", ascending=False)
        best = res.iloc[0]
        g = best.file if (best.beats_default >= WIN and len(y) >= MIN_ALL) else BASE
        choice[col] = {}
        for s_, grp in y.groupby("source"):
            m = y.index.isin(grp.index)
            if m.sum() < MIN_CH: choice[col][s_] = g; continue
            ii = [RNG.integers(0, m.sum(), m.sum()) for _ in range(B)]
            bb = boot(preds[BASE][col].values[m], yt[m], ii)
            sc = {k: (pearsonr(preds[k][col].values[m], yt[m])[0], float((boot(preds[k][col].values[m], yt[m], ii) > bb).mean()))
                  for k in CANDS if k != BASE}
            k_ = max(sc, key=lambda k: sc[k][0])
            choice[col][s_] = k_ if (sc[k_][0] > pearsonr(preds[BASE][col].values[m], yt[m])[0] and sc[k_][1] >= WIN) else BASE
            print(f"{t} {s_} (n={m.sum()}): " + ", ".join(f"{k} r={v[0]:.3f} beats k4 {v[1]:.0%}" for k, v in sc.items()) + f" -> {choice[col][s_]}")
        print(f"{t} overall winner {best.file} (beats k4 in {best.beats_default:.0%}, n={len(y)}) -> overall choice {g}")
    out = pd.DataFrame(rows).round(3)
    out.to_csv(HERE / "evaluation.csv", index=False)
    pd.set_option("display.width", 220); print("\n", out.sort_values(["target", "pearson"], ascending=[True, False]).to_string(index=False))
    print(f"\ndecision: valence {choice[V]}, arousal {choice[A]}")
    if write:
        import duckdb
        tpl = pd.read_csv("/Users/magloireguillet/Downloads/hackathon/y_test_zero.csv")
        src = duckdb.connect().execute("SELECT id::BIGINT id, source FROM '/Users/magloireguillet/Downloads/hackathon/eda-v2/cache/test.parquet'"
                                       ).df().set_index("id").loc[tpl.id].source.values
        need = {k for c in choice.values() for k in c.values()} | {BASE}
        f = {k: pd.read_csv(FILES[k]) for k in need}
        assert all((d.id.values == tpl.id.values).all() for d in f.values())
        fin = pd.DataFrame({"id": tpl.id})
        for col in (V, A):
            out = f[BASE][col].values.copy()
            for s_, k in choice[col].items():
                if k == BASE: continue
                m = src == s_; x, b = f[k][col].values[m], out[m]
                out[m] = np.clip(b.mean() + b.std() * (x - x.mean()) / x.std(), 0, 1)
            fin[col] = np.round(out, 6)
        assert fin.notna().all().all() and len(fin) == len(tpl)
        fin.to_csv(HERE / "final" / "submission_rated.csv", index=False); print("wrote final/submission_rated.csv")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--write"]
    if not args: sys.exit(__doc__)
    main(args, "--write" in sys.argv)
