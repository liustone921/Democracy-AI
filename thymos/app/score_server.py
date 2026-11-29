"""Local scoring service for the Thymos v2 prototype screen (k3 distill, with k1 and k2 alongside).

Start:  /Users/magloireguillet/Code/Democracy-AI/.venv/bin/python -I /Users/magloireguillet/code/scratch/thymos-v2/score_server.py
        (first start fits on train and writes cache/; later starts load cache/. --refit forces a new fit.)
API:    POST http://127.0.0.1:8777/score  {"text": "...", "chamber": "assemblee|senat|uk_commons|us_congress"}
        GET  http://127.0.0.1:8777/health -> ok

Method = /Users/magloireguillet/Downloads/hackathon/nuit/build.py, imported as is (load, HV1, HV3, chunks, surface, composite,
text_features, to_scale convention). Fitting is copied from build.k1 / build.k2 / build.k3 line for line, only to keep the fitted
objects (build.py discards them). Same 250k reservoir train sample (seed 7), same alphas, same scaling to v3's mean and sd.
Single-text scaling: build.to_scale z-scores each component over the whole test set, so the cache stores that test mean and sd
of the raw prediction (and k1's per-language chunk clip bounds) and applies them to one text.

anger (per sentence) = arousal * (1 - valence) on the k3 0-1 scale, reported as its percentile (0-1) within the chamber's
test distribution of the same product computed from k3_distill.csv. High = high arousal and low valence.
top_words weight = coef x tf-idf value of each n-gram present, converted to 0-1 score units (x v3_sd / raw_sd).
"""
import json, re, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
CACHE_F = HERE / "cache" / "artefacts.npz"
NUIT = Path("/Users/magloireguillet/Downloads/hackathon/nuit")
sys.path.insert(0, str(NUIT))
sys.argv = [a for a in sys.argv if a != "--rows"]  # build.py reads --rows at import; never pass it
import build as B  # noqa: E402  (also puts audit-modele on sys.path)
from sklearn.utils import murmurhash3_32  # noqa: E402

CHAMBERS = ["assemblee", "senat", "uk_commons", "us_congress"]
K2_ARO = {"excl_sent": 1, "end_excl": 1, "quest_sent": 1, "caps": 1, "rep_punct": 1, "stage": 1, "short_sent": 1, "interj": 1, "absV": 1, "lexA": 1}
K2_VAL = {"lexV": 2, "thanks": 1, "applause": 1, "protest": -1}  # both copied verbatim from build.k2
TGT = {"V": "nrc_V_mean", "A": "nrc_A_mean"}


# ---------- shared scoring primitives (used by fit and by serve) ----------
def k1_raw(texts, coef, b, clip=None):
    """build.k1 scoring for one language: chunk, predict, clip at mu +- 2.5 sd, word-weighted mean. Returns (scores, chunk mu, sd)."""
    c, own, nw = B.chunks(texts)
    s = np.empty(len(c))
    for i in range(0, len(c), 100_000):
        s[i:i + 100_000] = B.HV1.transform(c[i:i + 100_000]) @ coef + b
    mu, sd = (s.mean(), s.std()) if clip is None else clip
    s = np.clip(s, mu - 2.5 * sd, mu + 2.5 * sd)
    n = len(texts)
    return np.bincount(own, s * nw, n) / np.bincount(own, nw, n), mu, sd


def k3_X(texts, sources, idf):
    X = B.HV3.transform(texts)
    X.data = np.log(X.data) + 1  # TfidfTransformer(sublinear_tf=True), then idf, then l2 norm (its defaults)
    X = X @ sparse.diags(idf.astype(np.float32))
    X = sparse.csr_matrix(X)
    nrm = np.sqrt(np.asarray(X.multiply(X).sum(1))).ravel(); nrm[nrm == 0] = 1
    X = sparse.diags(1 / nrm) @ X
    src = np.array([[s == c for c in CHAMBERS] for s in sources], np.float32)
    return sparse.hstack([X, src]).tocsr()


# ---------- fit ----------
def fit():
    from sklearn.feature_extraction.text import TfidfTransformer
    from sklearn.linear_model import Ridge
    t0 = time.time(); log = lambda m: print(f"[fit {time.time() - t0:5.0f}s] {m}", flush=True)
    tpl, te, tr, v3 = B.load(); log(f"loaded test {len(te)} train {len(tr)}")
    assert sorted(tr.source.unique()) == CHAMBERS
    A = {}
    # k1 (build.k1)
    k1te, k1tr = {}, {}
    for t, tgt in TGT.items():
        pte, ptr = np.zeros(len(te)), np.zeros(len(tr))
        for lg in ("fr", "en"):
            m = (tr.lang == lg).values
            mdl = Ridge(alpha=3e-5 * m.sum(), solver="sparse_cg", max_iter=200).fit(B.HV1.transform(tr.clean_text.values[m]), tr[tgt].values[m])
            A[f"k1_coef_{t}_{lg}"], A[f"k1_b_{t}_{lg}"] = mdl.coef_, mdl.intercept_
            for d, p, nm in ((te, pte, "te"), (tr, ptr, "tr")):
                mt = (d.lang == lg).values
                p[mt], mu, sd = k1_raw(d.clean_text.values[mt], mdl.coef_, mdl.intercept_)
                if nm == "te": A[f"k1_clip_{t}_{lg}"] = np.array([mu, sd])
        k1te[tgt], k1tr[tgt] = pte, ptr
        log(f"k1 {t} done")
    # k2 (build.k2)
    ft, fr = B.surface(te), B.surface(tr)
    med = np.median(k1tr["nrc_V_mean"])
    ft["absV"], fr["absV"] = np.abs(k1te["nrc_V_mean"] - med), np.abs(k1tr["nrc_V_mean"] - med)
    ft["lexA"], fr["lexA"], ft["lexV"], fr["lexV"] = k1te["nrc_A_mean"], k1tr["nrc_A_mean"], k1te["nrc_V_mean"], k1tr["nrc_V_mean"]
    cols = list(K2_ARO) + ["lexV", "thanks", "applause", "protest"]
    A["k2_cols"] = np.array(cols); A["k2_mean"] = fr[cols].mean().values; A["k2_std"] = fr[cols].std().values; A["k1tr_medV"] = med
    raw = {"k1": {"V": k1te["nrc_V_mean"], "A": k1te["nrc_A_mean"]},
           "k2": {"V": B.composite(ft, fr, K2_VAL), "A": B.composite(ft, fr, K2_ARO)}}
    log("k2 done")
    # k3 (build.k3)
    trf = pd.concat([tr.reset_index(drop=True), B.text_features(tr.clean_text).reset_index(drop=True)], axis=1)
    pv, pa = B.composite(trf, trf, B.VAL), B.composite(trf, trf, B.ARO)
    Xtr = B.HV3.transform(tr.clean_text.values)
    tf = TfidfTransformer(sublinear_tf=True).fit(Xtr); Xtr = tf.transform(Xtr)
    Xtr = sparse.hstack([Xtr, pd.get_dummies(tr.source).values.astype(np.float32)]).tocsr()
    A["k3_idf"] = tf.idf_
    raw["k3"] = {}
    for t, y in (("V", pv), ("A", pa)):
        mdl = Ridge(alpha=2.0, solver="sparse_cg", max_iter=300).fit(Xtr, y)
        A[f"k3_coef_{t}"], A[f"k3_b_{t}"] = mdl.coef_, mdl.intercept_
        p = np.empty(len(te))
        for b in range(0, len(te), 50_000):
            p[b:b + 50_000] = k3_X(te.clean_text.values[b:b + 50_000], te.source.values[b:b + 50_000], tf.idf_) @ mdl.coef_ + mdl.intercept_
        raw["k3"][t] = p
        log(f"k3 {t} done")
    # to_scale stats + check against the shipped component files
    for t, col in (("V", B.V), ("A", B.A)):
        A[f"v3_{t}"] = np.array([v3[col].values.mean(), v3[col].values.std()])
    check = {}
    for k, f in (("k1", "k1_native_lexicon"), ("k2", "k2_intensity"), ("k3", "k3_distill")):
        ref = pd.read_csv(NUIT / "components" / f"{f}.csv"); assert (ref.id.values == tpl.id.values).all()
        for t, col in (("V", B.V), ("A", B.A)):
            r = raw[k][t]; A[f"{k}_raw_{t}"] = np.array([r.mean(), r.std()])
            mine = B.to_scale(r, v3[col].values)
            check[f"{k}_{t}"] = {"r": round(float(np.corrcoef(mine, ref[col].values)[0, 1]), 6),
                                 "max_abs_diff": round(float(np.abs(mine - ref[col].values).max()), 6)}
    log(f"reproduction check vs components/*.csv: {check}")
    # chamber reference distributions: k3_distill.csv (+ source from test.parquet via build.load's join)
    ref = pd.read_csv(NUIT / "components" / "k3_distill.csv")
    for c in CHAMBERS:
        m = (te.source == c).values
        v, a = ref[B.V].values[m], ref[B.A].values[m]
        A[f"ref_V_{c}"], A[f"ref_A_{c}"], A[f"ref_anger_{c}"] = np.sort(v), np.sort(a), np.sort(a * (1 - v))
    A["check"] = np.array(json.dumps(check)); A["fit_seconds"] = time.time() - t0
    CACHE_F.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE_F, **A)
    log(f"cache written {CACHE_F} ({CACHE_F.stat().st_size / 1e6:.1f} MB)")


# ---------- serve ----------
class Model:
    def __init__(self):
        z = np.load(CACHE_F, allow_pickle=False)
        self.a = {k: z[k] for k in z.files}
        self.k2_cols = list(self.a["k2_cols"])

    def scale(self, k, t, raw):
        mu, sd = self.a[f"{k}_raw_{t}"]; rm, rs = self.a[f"v3_{t}"]
        return np.clip(rm + rs * (np.asarray(raw) - mu) / sd, 0, 1)

    def pct(self, arr, x):
        return float(np.searchsorted(arr, x, side="right") / len(arr))

    def score(self, text, chamber):
        t0 = time.perf_counter()
        a, lg = self.a, B.LANG[chamber]
        text = (text or "")[:20000]  # build.load
        # k3 on the text and on each sentence, in one matrix
        sents = [s for s in re.split(r"(?<=[.!?…])\s+", text.strip()) if s.strip()] or [text]
        X = k3_X([text] + sents, [chamber] * (1 + len(sents)), a["k3_idf"])
        k3 = {t: self.scale("k3", t, X @ a[f"k3_coef_{t}"] + a[f"k3_b_{t}"]) for t in ("V", "A")}
        v, ar = float(k3["V"][0]), float(k3["A"][0])
        # k1
        k1 = {t: float(k1_raw([text], a[f"k1_coef_{t}_{lg}"], a[f"k1_b_{t}_{lg}"], clip=a[f"k1_clip_{t}_{lg}"])[0][0]) for t in ("V", "A")}
        # k2 (single row of build.surface + k1 cues, standardised with the train stats)
        f = B.surface(pd.DataFrame({"clean_text": [text], "lang": [lg]}))
        f["absV"], f["lexA"], f["lexV"] = abs(k1["V"] - a["k1tr_medV"]), k1["A"], k1["V"]
        z = {c: np.clip((f[c].values[0] - m) / (s + 1e-12), -4, 4) for c, m, s in zip(self.k2_cols, a["k2_mean"], a["k2_std"])}
        k2 = {"V": float(np.mean([s * z[c] for c, s in K2_VAL.items()])), "A": float(np.mean([s * z[c] for c, s in K2_ARO.items()]))}
        # top contributing n-grams of the full text
        x = X[0]; idx, val = x.indices, x.data
        keep = idx < B.HV3.n_features
        idx, val = idx[keep], val[keep]
        names = {}
        for term in set(B.HV3.build_analyzer()(text)):
            names.setdefault(abs(murmurhash3_32(term, seed=0)) % B.HV3.n_features, []).append(term)
        top = {}
        for t, nm in (("A", "arousal"), ("V", "valence")):
            w = a[f"k3_coef_{t}"][idx] * val * a[f"v3_{t}"][1] / a[f"k3_raw_{t}"][1]
            o = np.argsort(-np.abs(w))[:10]
            top[nm] = [{"term": " / ".join(sorted(names.get(int(idx[i]), ["?"]))), "weight": round(float(w[i]), 5)} for i in o]
        anger_ref = a[f"ref_anger_{chamber}"]
        return {
            "version": "k3", "label": "Mesure par nos modèles (k3), sans IA générative", "chamber": chamber,
            "valence": round(v, 4), "arousal": round(ar, 4),
            "pct_valence": round(self.pct(a[f"ref_V_{chamber}"], v), 4), "pct_arousal": round(self.pct(a[f"ref_A_{chamber}"], ar), 4),
            "k1": {"valence": round(float(self.scale("k1", "V", k1["V"])), 4), "arousal": round(float(self.scale("k1", "A", k1["A"])), 4)},
            "k2": {"valence": round(float(self.scale("k2", "V", k2["V"])), 4), "arousal": round(float(self.scale("k2", "A", k2["A"])), 4)},
            "sentences": [{"text": s, "valence": round(float(sv), 4), "arousal": round(float(sa), 4),
                           "anger": round(self.pct(anger_ref, sa * (1 - sv)), 4)}
                          for s, sv, sa in zip(sents, k3["V"][1:], k3["A"][1:])],
            "anger_definition": "percentile within the chamber's k3 test distribution of arousal * (1 - valence)",
            "top_words": top,
            "ms": round((time.perf_counter() - t0) * 1000, 1),
        }


def serve():
    model = Model()

    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers(); self.wfile.write(data)

        def do_OPTIONS(self): self._send(204, b"", "text/plain")

        def do_GET(self):
            self._send(200, b"ok", "text/plain") if self.path == "/health" else self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/score": return self._send(404, {"error": "not found"})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                ch = req.get("chamber", "assemblee")
                if ch not in CHAMBERS: return self._send(400, {"error": f"chamber must be one of {CHAMBERS}"})
                self._send(200, model.score(str(req.get("text", "")), ch))
            except Exception as e:
                self._send(500, {"error": repr(e)})

        def log_message(self, *a): pass

    print("serving on http://127.0.0.1:8777", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8777), H).serve_forever()


if __name__ == "__main__":
    if "--refit" in sys.argv or not CACHE_F.exists():
        fit()
    if "--fit-only" not in sys.argv:
        serve()
