"""Hi!ckathon 2026, night library: builds every component in components/ from x_test text + features and artefacts fitted on train.

Run:  /Users/magloireguillet/Code/Democracy-AI/.venv/bin/python -I build.py            (full: ~372k test rows)
      ... build.py --rows 10000                                                     (live check on the first 10,000 test rows)
No pretrained model, no external data, no AutoML. Fitted only on train text/features (pseudo-targets built from provided features).
Components (all rescaled to v3's mean/sd per target; only matters for CCC/MSE):
  k1_native_lexicon  induced word lexicon on NATIVE text (ridge of nrc_V_mean / nrc_A_mean on L1-normalised word counts, per language),
                     scored per 100-word chunk, chunk score clipped, word-weighted mean (mimics chunk-weighted target)
  k2_intensity       arousal = unit-weight composite of our own surface intensity cues (no sign); valence = unit-weight polarity cues + k1
  k3_distill         hashed TF-IDF 1-2 gram ridge trained on train text to predict the Dawes multi-cue composite (denoised pseudo-target)
  k4_v3_fixed        v3 with: chair blocks graded by k3 deviation, identical texts averaged, short formulaic texts re-scored natively (valence only)
  k5_committee       z-mean of k4, k3, k1/k2 and the c2 Dawes probe (equal weights, fixed a priori)
  k6_en_arousal      k4, except arousal in uk_commons and us_congress = k3, calibrated to v3's mean and sd in that chamber
                     (k3 chosen over k2 and z-mean(k2,k3) by mean r with {k1, v1}; rule fixed 12:47 in PROGRESS.md). Valence = k4.
  k7_blend           per target and chamber: (1-w) z(k4) + w z(k3), w = 0.5 * inverse-disagreement share vs consensus z-mean(k1,k2),
                     recalibrated to k4's chamber mean and sd (rule fixed 12:47 in PROGRESS.md)
"""
import re, sys, time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import Ridge

T0 = time.time()
NUIT = Path(__file__).resolve().parent
COMP = NUIT / "components"
CACHE = Path("/Users/magloireguillet/Downloads/hackathon/eda-v2/cache")
DATA = Path("/Users/magloireguillet/Downloads/hackathon")
AUD = DATA / "audit-modele"
V3F = Path("/Users/magloireguillet/Downloads/human_ratings_v3.csv")
V, A = "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"
SEED, NTRAIN, CHUNK = 7, 250_000, 100
sys.path.insert(0, str(AUD))
from audit import VAL, ARO, composite, text_features  # Dawes specs fixed a priori in the audit

NROWS = int(sys.argv[sys.argv.index("--rows") + 1]) if "--rows" in sys.argv else None
log = lambda m: print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)
TOK = re.compile(r"\w+", re.U)
LANG = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en"}

INTERJ = {"fr": r"\b(?:ah|oh|eh|hélas|bravo|scandale|scandaleux|honte|honteux|inadmissible|incroyable|assez|zut|quoi|allons|voyons|"
                r"mensonge|menteur|démission|vraiment|jamais|absolument|exactement|évidemment)\b",
          "en": r"\b(?:oh|ah|hear|shame|nonsense|outrageous|disgrace|disgraceful|rubbish|absolutely|never|really|ridiculous|"
                r"scandal|appalling|shocking|unbelievable|indeed|resign|lies|liar)\b"}
STAGE = r"[(\[][^()\[\]]{0,200}\b(?:applaudissements|exclamations|protestations|rires|interruptions?|murmures|huées|vives|bruit|" \
        r"laughter|interruption|hon\. members?|cheers|uproar)\b"
THANKS = r"\b(?:merci|remercie|remercier|félicite|bravo|thank|thanks|grateful|congratulate|welcome|pleased|delighted)\b"
PROTEST = r"[(\[][^()\[\]]{0,200}\b(?:protestations|exclamations|huées|murmures|uproar|interruption)\b"
APPLAUSE = r"[(\[][^()\[\]]{0,200}\b(?:applaudissements|cheers|rires|laughter)\b"


def load():
    con = duckdb.connect(); con.execute("SET memory_limit='5GB'"); con.execute("SET threads=8")
    tpl = pd.read_csv(DATA / "y_test_zero.csv")
    need = sorted((set(VAL) | set(ARO) | {"log_n_words"}) - {"txt_reaction_marker"})
    cols = ", ".join("t." + c for c in need)
    te = con.execute(f"""SELECT t.id::BIGINT id, t.source, t.clean_text, g.category, {cols}
        FROM '{CACHE}/test.parquet' t JOIN '{CACHE}/test_tags.parquet' g USING (id)""").df()
    te = te.set_index("id").loc[tpl.id].reset_index()
    tr = con.execute(f"""SELECT t.source, t.clean_text, {cols} FROM '{CACHE}/train.parquet' t
        USING SAMPLE {NTRAIN} ROWS (reservoir, {SEED})""").df()
    v3 = pd.read_csv(V3F); assert (v3.id.values == tpl.id.values).all()
    if NROWS:
        te, tpl, v3 = te.head(NROWS).copy(), tpl.head(NROWS).copy(), v3.head(NROWS).copy()
    for d in (te, tr):
        d["clean_text"] = d.clean_text.fillna("").str.slice(0, 20000)
        d["lang"] = d.source.map(LANG)
    return tpl, te, tr, v3


def zs(x):
    x = np.asarray(x, float); return (x - x.mean()) / (x.std() + 1e-12)


def to_scale(z, ref):
    return np.clip(ref.mean() + ref.std() * zs(z), 0, 1)


# ---------- k1: induced native lexicon, chunk scoring ----------
HV1 = HashingVectorizer(n_features=2 ** 19, alternate_sign=False, norm="l1", token_pattern=r"(?u)\b\w+\b", dtype=np.float32)


def chunks(texts):
    """Split each text into consecutive CHUNK-word chunks; returns chunk strings, owner row, word count."""
    out, own, nw = [], [], []
    for i, t in enumerate(texts):
        w = TOK.findall(t.lower()) or [""]
        for s in range(0, len(w), CHUNK):
            c = w[s:s + CHUNK]; out.append(" ".join(c)); own.append(i); nw.append(len(c))
    return out, np.array(own), np.array(nw, float)


def k1(frames, tr):
    res = [{} for _ in frames]
    for tgt in ("nrc_V_mean", "nrc_A_mean"):
        ps = [np.zeros(len(f)) for f in frames]
        for lg in ("fr", "en"):
            m = (tr.lang == lg).values
            y = tr[tgt].values[m]
            X = HV1.transform(tr.clean_text.values[m])
            mdl = Ridge(alpha=3e-5 * m.sum(), solver="sparse_cg", max_iter=200).fit(X, y)  # weak shrinkage toward mean word
            for te, p in zip(frames, ps):
                mt = (te.lang == lg).values
                if not mt.any(): continue
                c, own, nw = chunks(te.clean_text.values[mt])
                s = np.empty(len(c))
                for b in range(0, len(c), 100_000):
                    s[b:b + 100_000] = mdl.predict(HV1.transform(c[b:b + 100_000]))
                mu, sd = s.mean(), s.std()
                s = np.clip(s, mu - 2.5 * sd, mu + 2.5 * sd)  # an LLM chunk score saturates
                num = np.bincount(own, s * nw, mt.sum()); den = np.bincount(own, nw, mt.sum())
                p[mt] = num / den
        for r, p in zip(res, ps): r[tgt] = p
        log(f"k1 {tgt} done")
    return res


# ---------- k2: surface intensity cues, unit weights ----------
def surface(df):
    s = df.clean_text
    n = s.str.split().str.len().clip(lower=1).astype(float)
    sent = s.str.count(r"[.!?…]+").clip(lower=1).astype(float)
    f = pd.DataFrame({
        "excl_sent": s.str.count(r"!+") / sent, "end_excl": s.str.strip().str.endswith("!").astype(float),
        "quest_sent": s.str.count(r"\?+") / sent, "caps": s.str.count(r"\b[A-ZÀ-Ý]{3,}\b") / n,
        "rep_punct": s.str.count(r"[!?]{2,}|\.\.\.|…") / n, "stage": s.str.contains(STAGE, case=False, regex=True).astype(float),
        "short_sent": -np.log1p(n / sent),
        "thanks": s.str.count(THANKS, flags=re.I) / n, "applause": s.str.contains(APPLAUSE, case=False, regex=True).astype(float),
        "protest": s.str.contains(PROTEST, case=False, regex=True).astype(float),
    })
    f["interj"] = 0.0
    for lg, pat in INTERJ.items():
        m = (df.lang == lg).values
        f.loc[m, "interj"] = (s[m].str.count(pat, flags=re.I) / n[m]).values
    return f


def k2(te, tr, k1te, k1tr):
    ft, fr = surface(te), surface(tr)
    ft["absV"], fr["absV"] = np.abs(k1te["nrc_V_mean"] - np.median(k1tr["nrc_V_mean"])), np.abs(k1tr["nrc_V_mean"] - np.median(k1tr["nrc_V_mean"]))
    ft["lexA"], fr["lexA"] = k1te["nrc_A_mean"], k1tr["nrc_A_mean"]
    ft["lexV"], fr["lexV"] = k1te["nrc_V_mean"], k1tr["nrc_V_mean"]
    aro = {"excl_sent": 1, "end_excl": 1, "quest_sent": 1, "caps": 1, "rep_punct": 1, "stage": 1, "short_sent": 1, "interj": 1, "absV": 1, "lexA": 1}
    val = {"lexV": 2, "thanks": 1, "applause": 1, "protest": -1}
    return composite(ft, fr, val), composite(ft, fr, aro), ft


# ---------- k3: distillation of the Dawes composite ----------
HV3 = HashingVectorizer(n_features=2 ** 20, alternate_sign=False, norm=None, ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b|[!?]|\.\.\.|…",
                        dtype=np.float32)  # punctuation kept as tokens: "!" and "?" carry arousal


def k3(te, tr):
    trf = pd.concat([tr.reset_index(drop=True), text_features(tr.clean_text).reset_index(drop=True)], axis=1)
    pv, pa = composite(trf, trf, VAL), composite(trf, trf, ARO)
    Xtr = HV3.transform(tr.clean_text.values)
    tf = TfidfTransformer(sublinear_tf=True).fit(Xtr); Xtr = tf.transform(Xtr)
    src = pd.get_dummies(tr.source).values.astype(np.float32)
    Xtr = sparse.hstack([Xtr, src]).tocsr()
    out = {}
    srt = pd.get_dummies(te.source).reindex(columns=sorted(tr.source.unique()), fill_value=0).values.astype(np.float32)
    for name, y in (("V", pv), ("A", pa)):
        mdl = Ridge(alpha=2.0, solver="sparse_cg", max_iter=300).fit(Xtr, y)
        p = np.empty(len(te))
        for b in range(0, len(te), 50_000):
            Xb = sparse.hstack([tf.transform(HV3.transform(te.clean_text.values[b:b + 50_000])), srt[b:b + 50_000]]).tocsr()
            p[b:b + 50_000] = mdl.predict(Xb)
        out[name] = p
        log(f"k3 {name} done")
    return out


# ---------- k4: v3 fixes ----------
def k4(te, v3, k3o):
    out = {}
    v3v, v3a = v3[V].values.copy(), v3[A].values.copy()
    blocks = (np.round(v3v, 6) == 0.485166) & (np.round(v3a, 6) == 0.418416) | (np.round(v3v, 6) == 0.531914) & (np.round(v3a, 6) == 0.441545)
    key = te.clean_text.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    nwd = np.expm1(te.log_n_words.values)
    grp = key.map(key.value_counts())
    formula = ((grp >= 20) & (nwd <= 4)).values
    for col, base, kk in ((V, v3v, k3o["V"]), (A, v3a, k3o["A"])):
        p = base.copy()
        # 1. chair blocks: constant + deviation of k3 inside the block, scaled to half of v3's within-chamber sd outside blocks
        for src in te.source.unique():
            b = blocks & (te.source == src).values
            if b.sum() < 2: continue
            sd_out = base[~blocks & (te.source == src).values].std()
            p[b] = base[b] + 0.5 * sd_out * zs(kk[b])
        # 2. short formulaic texts (>= 20 copies, <= 4 words): k3 native-text value mapped to v3 scale by within-formula regression
        fm = formula
        if col == V and fm.sum() > 10:  # valence only: the translation artefact is a valence problem; v3's arousal kept
            g = pd.DataFrame({"k": key[fm].values, "v3": p[fm], "k3": kk[fm]}).groupby("k").mean()
            slope = np.cov(g.k3, g.v3)[0, 1] / g.k3.var() if len(g) > 2 else 0
            slope = max(slope, 0.5 * base.std() / (kk.std() + 1e-12))  # keep a positive link
            g["new"] = g.v3.mean() + slope * (g.k3 - g.k3.mean())
            p[fm] = key[fm].map(g.new).values
        # 3. identical texts: same text, same prediction (group mean)
        p = pd.Series(p).groupby(key.values).transform("mean").values
        out[col] = np.clip(p, 0, 1)
    return out, blocks, formula


def write(name, tpl, pv, pa, ref, raw=False):
    if not raw: pv, pa = to_scale(pv, ref[V].values), to_scale(pa, ref[A].values)
    assert len(pv) == len(tpl) and np.isfinite(pv).all() and np.isfinite(pa).all()
    pd.DataFrame({"id": tpl.id.values, V: np.round(pv, 6), A: np.round(pa, 6)}).to_csv(COMP / f"{name}{'_10k' if NROWS else ''}.csv", index=False)
    return pv, pa


def main():
    COMP.mkdir(exist_ok=True)
    tpl, te, tr, v3 = load(); log(f"loaded test {len(te)} train {len(tr)}")
    k1te, k1tr = k1([te, tr], tr)  # train scores are in-sample: only used to standardise k2 cues
    out = {}
    out["k1_native_lexicon"] = write("k1_native_lexicon", tpl, k1te["nrc_V_mean"], k1te["nrc_A_mean"], v3)
    v2, a2, _ = k2(te, tr, k1te, k1tr)
    out["k2_intensity"] = write("k2_intensity", tpl, v2, a2, v3); log("k2 done")
    k3o = k3(te, tr)
    out["k3_distill"] = write("k3_distill", tpl, k3o["V"], k3o["A"], v3)
    k4o, blocks, formula = k4(te, v3, k3o)
    out["k4_v3_fixed"] = write("k4_v3_fixed", tpl, k4o[V], k4o[A], v3); log(f"k4 done blocks {blocks.sum()} formula {formula.sum()}")
    c2 = pd.read_csv(AUD / "candidates" / "c2_probe_dawes.csv")
    if NROWS: c2 = c2.head(NROWS)
    cv = np.mean([zs(out["k4_v3_fixed"][0]), zs(out["k3_distill"][0]), zs(out["k1_native_lexicon"][0]), zs(c2[V].values)], axis=0)
    ca = np.mean([zs(out["k4_v3_fixed"][1]), zs(out["k3_distill"][1]), zs(out["k2_intensity"][1]), zs(c2[A].values)], axis=0)
    write("k5_committee", tpl, cv, ca, v3)
    src = te.source.values
    # k6: English chambers' arousal from k3, at v3's per-chamber mean and spread
    a6 = out["k4_v3_fixed"][1].copy()
    for s in ("uk_commons", "us_congress"):
        m = src == s
        a6[m] = np.clip(v3[A].values[m].mean() + v3[A].values[m].std() * zs(out["k3_distill"][1][m]), 0, 1)
    write("k6_en_arousal", tpl, out["k4_v3_fixed"][0], a6, v3, raw=True)
    # k7: shrunk inverse-disagreement blend of k4 and k3 per target and chamber
    k7o, W7 = [], {}
    for j, t in ((0, "V"), (1, "A")):
        p = out["k4_v3_fixed"][j].copy()
        for s in np.unique(src):
            m = src == s
            k4m, k3m = out["k4_v3_fixed"][j][m], out["k3_distill"][j][m]
            c = zs(zs(out["k1_native_lexicon"][j][m]) + zs(out["k2_intensity"][j][m]))
            d3, d4 = 1 - np.corrcoef(k3m, c)[0, 1], 1 - np.corrcoef(k4m, c)[0, 1]
            w = 0.5 * (1 / d3) / (1 / d3 + 1 / d4); W7[f"{t}_{s}"] = round(w, 3)
            p[m] = np.clip(k4m.mean() + k4m.std() * zs((1 - w) * zs(k4m) + w * zs(k3m)), 0, 1)
        k7o.append(p)
    write("k7_blend", tpl, k7o[0], k7o[1], v3, raw=True); log(f"k6, k7 done; k7 weights on k3: {W7}")
    (COMP / "DESCRIPTIONS.txt").write_text("\n".join(l.strip() for l in __doc__.split("Components")[1].splitlines()[1:] if l.strip()) + "\n")
    log("all done")


if __name__ == "__main__":
    main()
