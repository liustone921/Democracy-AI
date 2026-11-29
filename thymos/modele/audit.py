"""Audit of the team's v1/v3 leaderboard predictions and label-free improvement candidates (Hi!ckathon 2026).

Reads only: test/train parquet caches, tag files, v1/v3 prediction files, y_test_zero.csv.
Writes: candidates/*.csv, results.json.  Run (about 3 minutes, < 6 GB RAM):
    /Users/magloireguillet/Code/Democracy-AI/.venv/bin/python -I audit.py
Blend helper once a probe has a leaderboard score (r = score of each file on one target):
    .venv/bin/python -I audit.py --blend R_V3_V R_V3_A R_PROBE_V R_PROBE_A
No pretrained model, no external data: provided features, our own regex text features, train-fitted z-scores.
"""

import json, sys, time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

T0 = time.time()
OUT = Path(__file__).resolve().parent
CAND = OUT / "candidates"
CACHE = Path("/Users/magloireguillet/Downloads/hackathon/eda-v2/cache")
DATA = Path("/Users/magloireguillet/Downloads/hackathon")
V1F, V3F = Path("/Users/magloireguillet/Downloads/human_ratings.csv"), Path("/Users/magloireguillet/Downloads/human_ratings_v3.csv")
V, A = "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"
CONST = {"FR": (0.485166, 0.418416), "EN": (0.531914, 0.441545)}  # v3's two constant pairs
LAMBDA = 0.5  # chair fill: share of v1's within-block deviation put back
SEED = 7
R = {}

# Dawes unit-weight composites: indicator -> sign, chosen a priori from the feature dictionary meaning.
VAL = {"nrc_V_mean": 1, "nrc_V_median": 1, "nrc_V_fraction_above_060": 1, "nrc_V_fraction_below_040": -1,
       "ctx_extreme_positive_fraction": 1, "ctx_extreme_negative_fraction": -1, "ctx_negative_high_arousal_fraction": -1,
       "en_positive_frame_density": 1, "en_negative_frame_density": -1, "en_thanks_density": 1,
       "en_cooperation_density": 1, "en_confrontation_density": -1}
ARO = {"nrc_A_mean": 1, "nrc_A_fraction_above_060": 1, "nrc_A_fraction_below_040": -1, "ctx_high_arousal_fraction": 1,
       "ctx_negative_high_arousal_fraction": 1, "ctx_lexical_emotional_magnitude_mean": 1,
       "en_exclamation_sentence_fraction": 1, "native_exclamation_sentence_fraction": 1, "repeated_punctuation_density": 1,
       "en_intensifier_density": 1, "en_emphasis_density": 1, "en_confrontation_density": 1, "txt_reaction_marker": 1}


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def text_features(s: pd.Series) -> pd.DataFrame:
    """Our own surface features on clean_text (regex only)."""
    n = s.str.split().str.len().clip(lower=1)
    return pd.DataFrame({
        "txt_excl": s.str.count("!") / n, "txt_quest": s.str.count(r"\?") / n,
        "txt_upper": s.str.count(r"\b[A-Z]{3,}\b") / n, "txt_ellipsis": s.str.count(r"\.\.\.|…") / n,
        "txt_reaction_marker": s.str.contains(
            r"[(\[][^()\[\]]{0,200}\b(?:applaudissements|exclamations|protestations|rires|interruptions?|murmures|huées"
            r"|laughter|interruption)\b", case=False, regex=True).astype(float),
        "txt_repeat": s.str.count(r"\b(\w{3,})\b(?:\W+\1\b)+") / n,
    })


def load():
    con = duckdb.connect(); con.execute("SET memory_limit='6GB'")
    tpl = pd.read_csv(DATA / "y_test_zero.csv")
    num = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM '{CACHE}/test.parquet'").fetchall() if r[1] == "DOUBLE"]
    te = con.execute(f"""SELECT t.id::BIGINT AS id, t.source, t.clean_text, g.category, {", ".join("t." + c for c in num)}
        FROM '{CACHE}/test.parquet' t JOIN '{CACHE}/test_tags.parquet' g USING (id)""").df()
    te = te.set_index("id").loc[tpl.id].reset_index()
    need = sorted(set(VAL) | set(ARO) - {"txt_reaction_marker"} | {"nrc_hit_count_log", "log_n_words"})
    tr = con.execute(f"""SELECT source, clean_text, {", ".join(need)} FROM '{CACHE}/train.parquet'
        USING SAMPLE 300000 ROWS (reservoir, {SEED})""").df()
    v1, v3 = pd.read_csv(V1F), pd.read_csv(V3F)
    assert (v1.id.values == tpl.id.values).all() and (v3.id.values == tpl.id.values).all()
    return tpl, te, tr, num, v1, v3


def lexicon_variance(tr: pd.DataFrame) -> dict:
    """Var(nrc mean | n NRC hits) on train: tested for the shrinkage model tau2 + sigma2 / n (it does not hold)."""
    n = np.round(np.expm1(tr.nrc_hit_count_log)).astype(int)
    keep = n.isin([1, 2, 3, 4, 5, 10, 20, 50, 100])
    g = tr[keep].groupby(n[keep])[["nrc_V_mean", "nrc_A_mean"]].var()
    return {int(i): [round(float(x), 5) for x in row] for i, row in g.iterrows()}


def composite(df, tr, spec):
    """Dawes unit-weight composite: mean of train-standardized indicators (z clipped at +-4), signed a priori."""
    zs = [s * np.clip((df[c].values - tr[c].mean()) / (tr[c].std() + 1e-12), -4, 4) for c, s in spec.items()]
    return np.mean(zs, axis=0)


def to_scale(z, ref):
    """Rescale to the team's convention (mean 0.5, sd 0.1, as v3) and clip to [0, 1]."""
    z = (z - z.mean()) / z.std()
    return np.clip(ref.mean() + ref.std() * z, 0, 1)


def chair_fill(v3, v1, blocks):
    """Inside each constant block: constant + LAMBDA * (v1 - block mean of v1). Block means unchanged."""
    out = v3.copy()
    for b in blocks.values():
        out[b] = v3[b] + LAMBDA * (v1[b] - v1[b].mean())
    return np.clip(out, 0, 1)


def blend_weights(r3, rf, rho):
    """Pearson-optimal z-blend of two predictors given each one's score and their correlation."""
    Rm = np.array([[1, rho], [rho, 1]]); r = np.array([r3, rf])
    b = np.linalg.solve(Rm, r)
    if b[1] <= 0:  # the probe adds nothing: keep c1 alone (no negative weights)
        return 1.0, float(r3)
    return float(b[0] / b.sum()), float(np.sqrt(r @ b))


def main():
    tpl, te, tr, num, v1, v3 = load()
    R["rows"] = len(te); print(f"loaded {time.time() - T0:.0f}s")
    te = pd.concat([te, text_features(te.clean_text)], axis=1)
    tr = pd.concat([tr, text_features(tr.clean_text)], axis=1)
    nw = np.expm1(te.log_n_words.values)
    lenbin = pd.cut(nw, [-1, 3, 5, 10, 30, 100, 300, 1e9], labels=["1-3", "4-5", "6-10", "11-30", "31-100", "101-300", ">300"])
    P = {"v1V": v1[V].values, "v1A": v1[A].values, "v3V": v3[V].values, "v3A": v3[A].values}

    # 1. constant blocks of v3
    blocks = {k: (np.round(P["v3V"], 6) == a) & (np.round(P["v3A"], 6) == b) for k, (a, b) in CONST.items()}
    anyc = blocks["FR"] | blocks["EN"]
    R["blocks"] = {k: {"rows": int(b.sum()), "share": round(float(b.mean()), 4),
                       "by_source_category": {f"{s}/{c}": int(n) for (s, c), n in te[b].groupby(["source", "category"]).size().items()},
                       "share_over_30_words": round(float((nw[b] > 30).mean()), 3),
                       "v1_sd_in_block_V": round(float(P["v1V"][b].std()), 4), "v1_sd_in_block_A": round(float(P["v1A"][b].std()), 4)}
                   for k, b in blocks.items()}
    R["blocks"]["total_share"] = round(float(anyc.mean()), 4)
    R["clip"] = {k: [int((p == 0).sum()), int((p == 1).sum())] for k, p in P.items()}
    R["corr_v1_v3"] = {"V": round(corr(P["v1V"], P["v3V"]), 4), "A": round(corr(P["v1A"], P["v3A"]), 4)}
    R["corr_V_A"] = {"v1": round(corr(P["v1V"], P["v1A"]), 4), "v3": round(corr(P["v3V"], P["v3A"]), 4)}

    # 2. reverse engineering: what explains v1 / v3 outside the constant blocks
    Xf = te[num].values.astype(np.float32)
    src = te.source.astype("category").cat.codes.values[:, None].astype(np.float32)
    txt = te[[c for c in te.columns if c.startswith("txt_")]].values.astype(np.float32)
    rng = np.random.default_rng(SEED); idx = np.where(~anyc)[0]; rng.shuffle(idx); a, b = idx[:120000], idx[120000:200000]
    R["top_features"], R["explained"] = {}, {}
    for name, y in P.items():
        r = np.array([corr(Xf[~anyc, j], y[~anyc]) if Xf[~anyc, j].std() > 0 else 0 for j in range(Xf.shape[1])])
        R["top_features"][name] = [(num[j], round(float(r[j]), 3)) for j in np.argsort(-np.abs(r))[:8]]
        res = {}
        mu, sd = Xf[a].mean(0), Xf[a].std(0) + 1e-9
        p = Ridge(1.0).fit((Xf[a] - mu) / sd, y[a]).predict((Xf[b] - mu) / sd)
        res["ridge_214"] = 1 - ((y[b] - p) ** 2).mean() / y[b].var()
        for lab, X in [("hgb_214", Xf), ("hgb_214_source", np.hstack([Xf, src])), ("hgb_214_source_text", np.hstack([Xf, src, txt]))]:
            g = HistGradientBoostingRegressor(max_iter=250, max_leaf_nodes=63, random_state=SEED).fit(X[a], y[a])
            ph = g.predict(X[b]); res[lab] = 1 - ((y[b] - ph) ** 2).mean() / y[b].var()
        d = pd.DataFrame({"y": y[b], "p": ph, "s": te.source.values[b], "w": lenbin[b]})
        r2 = lambda q: round(float(1 - ((q.y - q.p) ** 2).mean() / q.y.var()), 3)
        res = {k: round(float(v), 3) for k, v in res.items()}
        res["by_source"] = {k: r2(q) for k, q in d.groupby("s")}
        res["by_length"] = {str(k): r2(q) for k, q in d.groupby("w", observed=True)}
        R["explained"][name] = res
        print(name, res["ridge_214"], res["hgb_214_source_text"], f"{time.time() - T0:.0f}s")

    # mass points: the most frequent texts and what v3 gives them
    vc = te.clean_text.value_counts()
    R["mass_share"] = {"top10": round(float(vc.head(10).sum() / len(te)), 4), "top100": round(float(vc.head(100).sum() / len(te)), 4)}
    top = te.assign(V3=P["v3V"], A3=P["v3A"])[te.clean_text.isin(vc.head(15).index)]
    R["mass_points"] = top.groupby("clean_text").agg(n=("V3", "size"), V3=("V3", "mean"), A3=("A3", "mean"),
                                                      cat=("category", "first")).sort_values("n", ascending=False).round(3).reset_index().to_dict("records")
    R["v3_by_length"] = te.assign(V3=P["v3V"], A3=P["v3A"]).groupby(lenbin, observed=True)[["V3", "A3"]].agg(["mean", "std"]).round(3).to_dict()
    R["v3_by_length"] = {str(k): v for k, v in R["v3_by_length"].items()}

    # 3. candidates
    R["lexicon_variance_by_hits"] = lexicon_variance(tr)
    fV, fA = composite(te, tr, VAL), composite(te, tr, ARO)
    C = {}
    C["c1_v3_chairfill"] = (chair_fill(P["v3V"], P["v1V"], blocks), chair_fill(P["v3A"], P["v1A"], blocks),
                            "v3, chair-turn constants replaced by constant + 0.5 x v1's within-block deviation (block means kept)")
    C["c2_probe_dawes"] = (to_scale(fV, P["v3V"]), to_scale(fA, P["v3A"]),
                           "Probe: unit-weight (Dawes) composite of 12 valence / 13 arousal provided or regex indicators, train z-scores; no team model")
    z = lambda x: (x - x.mean()) / x.std()
    for w in (0.7, 0.5):
        bv = w * z(C["c1_v3_chairfill"][0]) + (1 - w) * z(fV); ba = w * z(C["c1_v3_chairfill"][1]) + (1 - w) * z(fA)
        C[f"c3_blend_w{int(w * 100)}"] = (to_scale(bv, P["v3V"]), to_scale(ba, P["v3A"]),
                                         f"z-blend {w:.1f} x c1 + {1 - w:.1f} x c2 probe, rescaled to v3 mean/sd")
    proxies = {"nrc_V_mean": te.nrc_V_mean.values, "nrc_A_mean": te.nrc_A_mean.values,
               "excl_frac": te.en_exclamation_sentence_fraction.values}
    R["candidates"] = {}
    CAND.mkdir(exist_ok=True)
    allc = {"v1": (P["v1V"], P["v1A"], "team v1"), "v3": (P["v3V"], P["v3A"], "team v3"), **C}
    for name, (pv, pa, desc) in allc.items():
        assert len(pv) == len(tpl) and np.isfinite(pv).all() and np.isfinite(pa).all()
        R["candidates"][name] = {
            "desc": desc,
            "corr_v1": [round(corr(pv, P["v1V"]), 3), round(corr(pa, P["v1A"]), 3)],
            "corr_v3": [round(corr(pv, P["v3V"]), 3), round(corr(pa, P["v3A"]), 3)],
            "corr_proxy": {"V~nrc_V_mean": round(corr(pv, proxies["nrc_V_mean"]), 3),
                           "A~nrc_A_mean": round(corr(pa, proxies["nrc_A_mean"]), 3),
                           "A~excl_frac": round(corr(pa, proxies["excl_frac"]), 3)},
            "share_at_mode": round(float(pd.Series(np.round(pv, 6)).value_counts().iloc[0] / len(pv)), 4),
            "mean_sd": [round(float(pv.mean()), 4), round(float(pv.std()), 4), round(float(pa.mean()), 4), round(float(pa.std()), 4)],
        }
        if name in C:
            pd.DataFrame({"id": tpl.id, V: np.round(pv, 6), A: np.round(pa, 6)}).to_csv(CAND / f"{name}.csv", index=False)
    (CAND / "DESCRIPTIONS.txt").write_text("\n".join(f"{n}.csv: {d}" for n, (_, _, d) in C.items()) + "\n")

    # 4. cost of the constant (Pearson): best r if the block gets within-block signal of correlation rho_w and
    # within-block target sd sigma_w (share of total target sd): sqrt(r0^2 + pi * rho_w^2 * sigma_w^2)
    pi = float(anyc.mean())
    R["const_cost"] = [{"r0": r0, "rho_w": rw, "sigma_w": sw, "r_best": round(float(np.sqrt(r0 ** 2 + pi * rw ** 2 * sw ** 2)), 4)}
                       for r0 in (0.62, 0.71) for rw in (0.3, 0.6) for sw in (0.4, 0.7)]
    # 5. blend lookup: optimal weight and score for a probe score rF, given r(v3) and rho(c1, probe)
    rho = {"V": corr(C["c1_v3_chairfill"][0], fV), "A": corr(C["c1_v3_chairfill"][1], fA)}
    R["rho_c1_probe"] = {k: round(v, 3) for k, v in rho.items()}
    R["blend_table"] = {}
    for t, r3 in (("V", 0.62), ("V", 0.71), ("A", 0.62), ("A", 0.71)):
        rows = []
        for rf in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            w, best = blend_weights(r3, rf, rho[t])
            s70 = (0.7 * r3 + 0.3 * rf) / np.sqrt(0.49 + 0.09 + 0.42 * rho[t])
            rows.append({"r_probe": rf, "w_c1": round(w, 2), "r_best": round(best, 3), "r_blend_w70": round(float(s70), 3)})
        R["blend_table"][f"{t}_r3={r3}"] = rows
    R["seconds"] = round(time.time() - T0)
    (OUT / "results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
    print(json.dumps({k: R[k] for k in ("blocks", "rho_c1_probe", "lexicon_variance_by_hits", "seconds")}, indent=1))


def blend_cli(r3v, r3a, rfv, rfa):
    """After the probe is scored: write c4_blend_optimal.csv with the Pearson-optimal weights."""
    tpl = pd.read_csv(DATA / "y_test_zero.csv")
    c1, c2, v3 = (pd.read_csv(CAND / "c1_v3_chairfill.csv"), pd.read_csv(CAND / "c2_probe_dawes.csv"), pd.read_csv(V3F))
    z = lambda x: (x - x.mean()) / x.std()
    out = {"id": tpl.id}
    for col, r3, rf in ((V, r3v, rfv), (A, r3a, rfa)):
        w, best = blend_weights(r3, rf, corr(c1[col], c2[col]))
        out[col] = np.round(to_scale(w * z(c1[col].values) + (1 - w) * z(c2[col].values), v3[col].values), 6)
        print(f"{col}: weight on c1 = {w:.2f}, expected Pearson score = {best:.3f}")
    pd.DataFrame(out).to_csv(CAND / "c4_blend_optimal.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "--blend":
        blend_cli(*map(float, sys.argv[2:]))
    else:
        main()
