"""Hi!ckathon, prospective analyses for the foresight analyst (CAPS). Signal computed only from competition data.
1 diffusion between chambers, 2 persistence of anger shocks, 3 horizon scanning of themes, 4 conditional scenario numbers
for France 2027, 5 generative AI marker words. Writes results.json, fig/*.png, prospective.html (figures inlined).
Rows: substantive rows as trends.py (more than 5 words, not video, not procedural, at least one NRC word).
Anger = ctx_negative_high_arousal_fraction (share of words with negative valence and high arousal), in points of % of words.
Run: python -I prospective.py   (python -I prospective.py html  rebuilds the page only)."""
import json, sys, time, pathlib, base64
import duckdb, numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import grangercausalitytests
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

T0 = time.time()
W = pathlib.Path('/Users/magloireguillet/Downloads/hackathon/eda-v2'); CACHE = W / 'cache'; O = W / 'prospective'; F = O / 'fig'
F.mkdir(parents=True, exist_ok=True)
SRC = ['assemblee', 'senat', 'italia', 'uk_commons', 'us_congress']
NAME = {'assemblee': 'Assemblée', 'senat': 'Sénat', 'italia': 'Camera (Italie)', 'uk_commons': 'Commons', 'us_congress': 'Congress'}
COL = {'assemblee': '#3c65c7', 'senat': '#8a63a8', 'italia': '#3a8c74', 'uk_commons': '#aa782c', 'us_congress': '#d6402a'}
THEMES = ["economy", "finance", "social", "immigration", "europe", "climate", "health", "institutions", "defense", "digital"]
TNAME = dict(zip(THEMES, ["Économie", "Finances publiques", "Retraites, social", "Immigration", "Europe", "Climat, énergie",
                          "Santé", "Institutions", "International, défense", "Numérique, IA"]))
TNAME['all'] = 'Tous thèmes'
BREAKS = {'assemblee': [2014, 2017, 2020, 2021], 'italia': [2018]}   # transcription breaks found in trends.py
rng = np.random.default_rng(7)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .25})
R = {}


def seg(src, year):
    return sum(year >= b for b in BREAKS.get(src, []))


def savefig(fig, name):
    fig.tight_layout(); fig.savefig(F / f'{name}.png', dpi=120); plt.close(fig)


def bh(p):
    p = np.asarray(p, float); ok = ~np.isnan(p); q = np.full_like(p, np.nan)
    if ok.any(): q[ok] = multipletests(p[ok], method='fdr_bh')[1]
    return q


def load():
    con = duckdb.connect(); con.execute("SET threads=8; SET memory_limit='9GB'")
    LB = """CASE WHEN n_words<=10 THEN '6-10' WHEN n_words<=30 THEN '11-30' WHEN n_words<=100 THEN '31-100' ELSE '100+' END"""
    SEL = f"""SELECT p.source, p.date, p.year, TRY_CAST(substr(p.date,6,2) AS INT) AS mo, {LB} AS lenbin, t.theme,
        p.ctx_negative_high_arousal_fraction*100 AS g, p.nrc_V_mean AS v, p.nrc_A_mean AS a"""
    WH = """WHERE p.n_words > 5 AND NOT p.is_video AND t.category NOT IN ('chair_procedural','formula_opinion','placeholder')
        AND p.nrc_hit_count_log > 0 AND p.year IS NOT NULL"""
    d = con.execute(f"""{SEL} FROM '{CACHE}/train.parquet' p JOIN '{CACHE}/train_tags.parquet' t USING (id) {WH}
        UNION ALL {SEL} FROM '{CACHE}/italy.parquet' p JOIN '{CACHE}/italy_tags.parquet' t USING (id) {WH}""").df()
    d = d[d.mo.between(1, 12)].copy()
    d['ym'] = d.year * 12 + d.mo - 1; d['t'] = d.year + (d.mo - .5) / 12
    d['seg'] = [seg(s, y) for s, y in zip(d.source, d.year)]
    # composition-adjusted anger: minus the mean of the (length class x theme x segment) cell of the same chamber
    cell = d.groupby(['source', 'lenbin', 'theme', 'seg']).g.transform('mean')
    d['adj'] = d.g - cell + d.groupby('source').g.transform('mean')
    R['n_rows'] = {s: int(n) for s, n in d.source.value_counts().items()}
    R['span'] = {s: [str(x.date.min()), str(x.date.max())] for s, x in d.groupby('source')}
    print('loaded', len(d), time.time() - T0)
    return con, d


def compute():
    con, d = load()
    only = [a for a in sys.argv[1:] if a in ('diffusion', 'persistence', 'horizon', 'scenarios', 'genai')]
    if only and (O / 'results.json').exists(): R.update(json.load(open(O / 'results.json')))
    import traceback
    for f in (diffusion, persistence, horizon, scenarios):
        if not only or f.__name__ in only:
            try: f(d)
            except Exception: traceback.print_exc()
    if not only or 'genai' in only:
        try: genai(con)
        except Exception: traceback.print_exc()
    json.dump(R, open(O / 'results.json', 'w'), ensure_ascii=False, indent=1,
              default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('done', time.time() - T0)


# ------------------------------------------------------------------ helpers for time series
def resid(y, idx, src, period):
    """Residual of a series after a linear trend, season dummies (month or quarter) and transcription-segment steps."""
    df = pd.DataFrame({'y': y}, index=idx).dropna()
    if period == 'M': df['yr'] = df.index // 12; df['s'] = df.index % 12
    else: df['yr'] = df.index // 4; df['s'] = df.index % 4
    df['seg'] = [seg(src, int(yr)) for yr in df.yr]; df['tt'] = df.index - df.index.min()
    f = 'y ~ tt + C(s)' + (' + C(seg)' if df.seg.nunique() > 1 else '')
    m = smf.ols(f, df).fit()
    return pd.Series(m.resid, index=df.index)


_SC = {}


def series(d, theme, period, minn):
    if (theme, period) not in _SC: _SC[(theme, period)] = _series(d, theme, period, minn)
    return _SC[(theme, period)]


def _series(d, theme, period, minn):
    """Per chamber: anger (mean adjusted anger) and attention (share of substantive rows on the theme), by period."""
    key = 'ym' if period == 'M' else 'yq'
    out = {}
    for s, x in d.groupby('source'):
        x = x.assign(yq=x.year * 4 + (x.mo - 1) // 3)
        tot = x.groupby(key).size()
        sel = x if theme == 'all' else x[x.theme == theme]
        n = sel.groupby(key).size().reindex(tot.index).fillna(0)
        g = sel.groupby(key).adj.mean().reindex(tot.index)
        g[n < minn] = np.nan
        att = (n / tot).where(tot >= 50)
        out[s] = {'anger': g, 'att': att}
    return out


def ccf(x, y, L):
    """corr(x_t, y_{t+k}) for k in -L..L on standardised zero-filled arrays (zero = missing after standardising)."""
    n = len(x); r = []
    for k in range(-L, L + 1):
        a, b = (x[:n - k], y[k:]) if k >= 0 else (x[-k:], y[:n + k])
        m = (a != 0) & (b != 0)
        r.append(np.dot(a[m], b[m]) / np.sqrt(np.dot(a[m], a[m]) * np.dot(b[m], b[m])) if m.sum() > 10 else np.nan)
    return np.array(r)


def std0(z):
    z = (z - z.mean()) / z.std(); return z.fillna(0).values


# ------------------------------------------------------------------ 1. diffusion
def diffusion(d):
    print('diffusion', time.time() - T0)
    tests = []; curves = {}
    for theme in ['all'] + THEMES:
        period, L, minn = ('M', 12, 30) if theme == 'all' else ('Q', 4, 12)   # themes too thin per month: quarters, lags +-4 q = +-12 months
        S = series(d, theme, period, minn)
        for metric in ('anger', 'att'):
            if theme == 'all' and metric == 'att': continue
            res = {}
            for s in S:
                y = S[s][metric]
                if y.notna().mean() < .7 or y.notna().sum() < 30: continue
                res[s] = resid(y, y.index, s, period)
            srcs = [s for s in SRC if s in res]
            for i, a in enumerate(srcs):
                for b in srcs[i + 1:]:
                    lo = max(res[a].index.min(), res[b].index.min()); hi = min(res[a].index.max(), res[b].index.max())
                    idx = np.arange(lo, hi + 1)
                    ra, rb = res[a].reindex(idx), res[b].reindex(idx)
                    if (ra.notna() & rb.notna()).sum() < 30: continue
                    x, y = std0(ra), std0(rb)
                    r = ccf(x, y, L); stat = np.nanmax(np.abs(r)); kbest = int(np.nanargmax(np.abs(r))) - L
                    r_off = np.abs(np.delete(r, L)); stat_off = np.nanmax(r_off)
                    n = len(x); null = []; null_off = []
                    # null of independence: phase-randomised surrogates of one series (same spectrum, so same autocorrelation;
                    # circular shifts were rejected: a 60-quarter series allows only about 40 distinct shifts)
                    Yf = np.fft.rfft(y); NS = 2000
                    for _ in range(NS):
                        ph = np.exp(1j * rng.uniform(0, 2 * np.pi, len(Yf))); ph[0] = 1
                        if n % 2 == 0: ph[-1] = 1
                        ys = np.fft.irfft(Yf * ph, n); ys[y == 0] = 0; ys[(ys == 0) & (y != 0)] = 1e-9
                        rr = ccf(x, ys, L); null.append(np.nanmax(np.abs(rr))); null_off.append(np.nanmax(np.abs(np.delete(rr, L))))
                    p = (1 + np.sum(np.array(null) >= stat)) / (NS + 1)
                    p_off = (1 + np.sum(np.array(null_off) >= stat_off)) / (NS + 1)
                    # moving-block bootstrap CI of the correlation at the best lag (block = 12 months or 4 quarters)
                    k = kbest; a_, b_ = (x[:n - k], y[k:]) if k >= 0 else (x[-k:], y[:n + k])
                    m = (a_ != 0) & (b_ != 0); a_, b_ = a_[m], b_[m]; nb = len(a_); B = 12 if period == 'M' else 4
                    bs = []
                    for _ in range(1000):
                        st = rng.integers(0, nb - B, int(np.ceil(nb / B))); ii = np.concatenate([np.arange(q, q + B) for q in st])[:nb]
                        bs.append(np.corrcoef(a_[ii], b_[ii])[0, 1])
                    tests.append({'theme': theme, 'metric': metric, 'a': a, 'b': b, 'period': period, 'n': int(n),
                                  'best_lag': kbest, 'r_best': float(r[kbest + L]), 'ci': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                  'r0': float(r[L]), 'p': float(p), 'p_lead': float(p_off), 'null95': float(np.nanpercentile(null, 95)), 'null95_lead': float(np.nanpercentile(null_off, 95)),
                                  'lead_lag': int(np.nanargmax(np.abs(np.where(np.arange(-L, L + 1) == 0, np.nan, r)))) - L})
                    curves[f'{theme}|{metric}|{a}|{b}'] = r.tolist()
    q = bh([t['p'] for t in tests]); ql = bh([t['p_lead'] for t in tests])
    for t, qq, qql in zip(tests, q, ql): t['q'] = float(qq); t['q_lead'] = float(qql)
    # Granger tests (both directions) on the pairs significant before correction, lags 1..3 periods, minimum p over lags
    for t in tests:
        if t['p_lead'] > .05: continue
        period, L, minn = ('M', 12, 30) if t['theme'] == 'all' else ('Q', 4, 12)
        S = series(d, t['theme'], period, minn)
        ra = resid(S[t['a']][t['metric']], S[t['a']][t['metric']].index, t['a'], period)
        rb = resid(S[t['b']][t['metric']], S[t['b']][t['metric']].index, t['b'], period)
        j = pd.concat([ra.rename('a'), rb.rename('b')], axis=1).dropna()
        if len(j) < 30: continue
        g = {}
        for lab, cols in (('a_vers_b', ['b', 'a']), ('b_vers_a', ['a', 'b'])):
            gr = grangercausalitytests(j[cols].values, maxlag=3)
            g[lab] = float(min(v[0]['ssr_ftest'][1] for v in gr.values()))
        t['granger'] = g
    gp = [(i, k, v) for i, t in enumerate(tests) for k, v in t.get('granger', {}).items()]
    gq = bh([v for _, _, v in gp]) if gp else []
    for (i, k, _), qq in zip(gp, gq): tests[i].setdefault('granger_q', {})[k] = float(qq)
    R['diffusion'] = {'tests': tests, 'n_tests': len(tests), 'n_sig_q': int(sum(t['q'] < .05 for t in tests)),
                      'n_sig_lead_q': int(sum(t['q_lead'] < .05 for t in tests)),
                      'n_sig_lead_p': int(sum(t['p_lead'] < .05 for t in tests)),
                      'n_granger_q': int(sum(qq < .05 for qq in gq))}
    # figure: chamber-level monthly anger cross-correlations
    fig, axs = plt.subplots(2, 5, figsize=(14, 4.6), sharey=True); axs = axs.ravel(); i = 0
    for k, r in curves.items():
        th, me, a, b = k.split('|')
        if th != 'all' or i >= 10: continue
        t = next(t for t in tests if t['theme'] == 'all' and t['a'] == a and t['b'] == b)
        ax = axs[i]; i += 1
        ax.bar(range(-12, 13), r, color=['#d6402a' if l == 0 else '#3c65c7' for l in range(-12, 13)], width=.8)
        ax.set_title(f"{NAME[a]} puis {NAME[b]}\nq = {t['q']:.2f}", fontsize=8); ax.axhline(0, color='k', lw=.6)
        ax.set_xlabel('décalage (mois)', fontsize=7)
    axs[0].set_ylabel('corrélation'); axs[5].set_ylabel('corrélation')
    savefig(fig, 'd1_ccf_all')


# ------------------------------------------------------------------ 2. persistence
def persistence(d):
    print('persistence', time.time() - T0)
    out = {}; lp_curves = {}
    for s, x in d.groupby('source'):
        o = {}
        for per, key in (('mois', 'ym'), ('semaine', 'wk')):
            if key == 'wk':
                dt = pd.to_datetime(x.date, errors='coerce'); x = x.assign(wk=((dt - pd.Timestamp('1980-01-07')).dt.days // 7))
            g = x.groupby(key).adj.agg(['mean', 'var', 'size']); g = g[g['size'] >= (30 if key == 'ym' else 15)]
            full = g.reindex(np.arange(g.index.min(), g.index.max() + 1))
            if key == 'ym': e = resid(full['mean'], full.index, s, 'M')
            else:
                df = full[['mean']].dropna().copy(); df['tt'] = df.index - df.index.min()
                df['seg'] = [seg(s, 1980 + int(w * 7 / 365.25)) for w in df.index]; df['s'] = ((df.index * 7 / 365.25) % 1 * 12).astype(int)
                e = pd.Series(smf.ols('mean ~ tt + C(s)' + (' + C(seg)' if df.seg.nunique() > 1 else ''), df).fit().resid, index=df.index)
            e = e.reindex(full.index)
            samp = float((full['var'] / full['size']).mean())       # sampling noise of a period mean
            rel = max(1 - samp / float(e.var()), .05)                # reliability: share of variance that is signal
            def rho_of(ev):
                j = pd.DataFrame({'y': ev, 'l': ev.shift(1)}).dropna()
                return float(np.dot(j.y, j.l) / np.dot(j.l, j.l))
            r_obs = rho_of(e); r_cor = min(r_obs / rel, .999)
            ev = e.values; nb = len(ev); B = 12 if key == 'ym' else 26; bs = []
            for _ in range(500):
                st = rng.integers(0, nb - B, int(np.ceil(nb / B))); ii = np.concatenate([np.arange(q, q + B) for q in st])[:nb]
                eb = pd.Series(ev[ii]); bs.append(min(rho_of(eb) / max(1 - samp / float(eb.var()), .05), .999))
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            hl = lambda r: float(np.log(.5) / np.log(r)) if 0 < r < 1 else (0.0 if r <= 0 else float('inf'))
            o[per] = {'rho_obs': r_obs, 'reliability': rel, 'rho': r_cor, 'rho_ci': [float(lo), float(hi)],
                      'half_life': hl(r_cor), 'half_life_ci': [hl(max(lo, 1e-6)), hl(hi)], 'n_periods': int(e.notna().sum()),
                      'sd_resid': float(e.std())}
            if key == 'ym':
                # local projections: response at h = 0..12 months to a large shock (residual above +2 SD, or below -2 SD)
                z = e / e.std(); lp = {}
                for sign in (1, -1):
                    shock = ((sign * z) > 2).astype(float).where(z.notna())
                    resp = []
                    for h in range(0, 13):
                        j = pd.DataFrame({'y': e.shift(-h), 'sh': shock, 'l1': e.shift(1)}).dropna()
                        m = sm.OLS(j.y, sm.add_constant(j[['sh', 'l1']])).fit(cov_type='HAC', cov_kwds={'maxlags': 12})
                        resp.append((float(m.params['sh']), float(1.96 * m.bse['sh'])))
                    lp['haut' if sign == 1 else 'bas'] = {'n_chocs': int(shock.sum()), 'reponse': resp}
                o['lp'] = lp
        out[s] = o
    R['persistence'] = out
    # June 2022: Assemblée minus Sénat by semester, composition-adjusted, row-level CI
    sem = d[d.source.isin(['assemblee', 'senat']) & (d.t >= 2021.0) & (d.t < 2024.5)].copy()
    sem['h'] = sem.year.astype(str) + np.where(sem.mo <= 6, 'S1', 'S2')
    rows = []
    for h, x in sem.groupby('h'):
        a, b = x[x.source == 'assemblee'].adj, x[x.source == 'senat'].adj
        rows.append({'semestre': h, 'ecart': float(a.mean() - b.mean()), 'ic': float(1.96 * np.sqrt(a.var() / len(a) + b.var() / len(b))),
                     'assemblee': float(a.mean()), 'senat': float(b.mean()), 'na': int(len(a)), 'ns': int(len(b))})
    R['juin2022_semestres'] = rows
    post = d[d.source.isin(['assemblee', 'senat']) & (d.t >= 2022 + 6.5 / 12) & (d.t < 2024.5)].copy()
    post['A'] = (post.source == 'assemblee').astype(int); post['tt'] = post.t - 2022.5
    m = smf.ols('adj ~ A * tt', post).fit(cov_type='cluster', cov_kwds={'groups': post.ym})
    R['juin2022_pente_ecart_par_an'] = (float(m.params['A:tt']), float(1.96 * m.bse['A:tt']))
    pre = d[d.source.isin(['assemblee', 'senat']) & (d.t >= 2021.0) & (d.t < 2022 + 5.5 / 12)]
    post2 = d[d.source.isin(['assemblee', 'senat']) & (d.t >= 2022 + 6.5 / 12) & (d.t < 2024.5)]
    def gap(x):
        a, b = x[x.source == 'assemblee'].adj, x[x.source == 'senat'].adj
        return float(a.mean() - b.mean()), float(np.sqrt(a.var() / len(a) + b.var() / len(b)))
    (g0, s0), (g1, s1) = gap(pre), gap(post2)
    R['juin2022_did_2021_base'] = (g1 - g0, 1.96 * np.hypot(s0, s1), g0, g1)
    # Sénat after the Assemblée data ends: 2022-07..2024-06 vs 2024-07..2026
    sn = d[d.source == 'senat']
    a, b = sn[(sn.t >= 2022.5) & (sn.t < 2024.5)].adj, sn[sn.t >= 2024.5].adj
    R['senat_2024_2026'] = {'avant': float(a.mean()), 'apres': float(b.mean()), 'ecart': float(b.mean() - a.mean()),
                            'ic': float(1.96 * np.sqrt(a.var() / len(a) + b.var() / len(b))), 'n_apres': int(len(b)), 'fin': str(sn.date.max())}
    # figures
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.3))
    for s in SRC:
        lp = out[s]['lp']['haut']['reponse']; v = np.array([r[0] for r in lp])
        axs[0].plot(range(13), v / v[0] if v[0] else v, color=COL[s], marker='o', ms=3, label=NAME[s])
    axs[0].axhline(0, color='k', lw=.7); axs[0].axhline(.5, color='k', lw=.5, ls=':')
    axs[0].set_xlabel('mois après le choc'); axs[0].set_ylabel('part du choc restante'); axs[0].legend(frameon=False, fontsize=7)
    axs[0].set_title('Réponse à un mois de colère très haute (projection locale)')
    rr = pd.DataFrame(rows)
    axs[1].errorbar(range(len(rr)), rr.ecart, yerr=rr.ic, fmt='o', color='#3c65c7')
    axs[1].set_xticks(range(len(rr)), rr.semestre, fontsize=7); axs[1].axvline(2.5, color='k', ls='--', lw=.8)
    axs[1].text(2.6, axs[1].get_ylim()[1] * .9, 'juin 2022', fontsize=7); axs[1].axhline(0, color='k', lw=.6)
    axs[1].set_ylabel('Assemblée moins Sénat (point)'); axs[1].set_title('Écart de colère par semestre, IC 95 %')
    savefig(fig, 'p1_persistence')


# ------------------------------------------------------------------ 3. horizon scanning
def horizon(d):
    print('horizon', time.time() - T0)
    rows = []
    for win, lo, hi in (('2008-2019', 2008, 2019), ('toute la période', 0, 9999)):
        for s, x in d[d.year.between(lo, hi)].groupby('source'):
            tot = x.groupby('ym').size()
            for th in THEMES:
                y = x[x.theme == th]
                if len(y) < 300: continue
                f = 'g ~ t + C(lenbin)' + (' + C(seg)' if y.seg.nunique() > 1 else '')
                m = smf.ols(f, y).fit(cov_type='cluster', cov_kwds={'groups': y.ym})
                sh = (y.groupby('ym').size().reindex(tot.index).fillna(0) / tot * 100)[tot >= 50]
                df = pd.DataFrame({'sh': sh}); df['t'] = df.index / 12; df['seg'] = [seg(s, int(i // 12)) for i in df.index]
                df['m'] = df.index % 12
                ma = smf.ols('sh ~ t + C(m)' + (' + C(seg)' if df.seg.nunique() > 1 else ''), df).fit(cov_type='HAC', cov_kwds={'maxlags': 12})
                rows.append({'window': win, 'source': s, 'theme': th, 'n': int(len(y)),
                             'anger_slope': float(m.params['t'] * 10), 'anger_ci': float(m.bse['t'] * 19.6), 'anger_p': float(m.pvalues['t']),
                             'anger_mean': float(y.g.mean()),
                             'att_slope': float(ma.params['t'] * 10), 'att_ci': float(ma.bse['t'] * 19.6), 'att_p': float(ma.pvalues['t']),
                             'att_mean': float(df.sh.mean())})
    H = pd.DataFrame(rows)
    for w in H.window.unique():
        k = H.window == w
        H.loc[k, 'anger_q'] = bh(H.loc[k, 'anger_p']); H.loc[k, 'att_q'] = bh(H.loc[k, 'att_p'])
    R['horizon'] = H.to_dict('records')
    flags = {}
    for w in H.window.unique():
        x = H[H.window == w]
        for th in THEMES:
            y = x[x.theme == th]
            flags[f'{w}|{th}'] = {'anger_up': y[(y.anger_slope > 0) & (y.anger_q < .05)].source.tolist(),
                                  'att_up': y[(y.att_slope > 0) & (y.att_q < .05)].source.tolist(),
                                  'anger_down': y[(y.anger_slope < 0) & (y.anger_q < .05)].source.tolist(),
                                  'att_down': y[(y.att_slope < 0) & (y.att_q < .05)].source.tolist()}
    R['horizon_flags'] = flags
    for w, nm in (('2008-2019', 'h1_2008'), ('toute la période', 'h2_full')):
        x = H[H.window == w]
        fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
        for ax, met, lab in ((axs[0], 'anger', 'colère, point par décennie'), (axs[1], 'att', 'attention, point de part par décennie')):
            for j, s in enumerate(SRC):
                y = x[x.source == s].set_index('theme').reindex(THEMES)
                pos = np.arange(len(THEMES)) + (j - 2) * .15
                sig = y[f'{met}_q'] < .05
                ax.errorbar(y[f'{met}_slope'], pos, xerr=y[f'{met}_ci'], fmt='none', ecolor=COL[s], alpha=.5, lw=.8)
                ax.scatter(y[f'{met}_slope'], pos, color=np.where(sig, COL[s], 'white'), edgecolor=COL[s], s=14, zorder=3, label=NAME[s])
            ax.axvline(0, color='k', lw=.7); ax.set_yticks(range(len(THEMES)), [TNAME[t] for t in THEMES]); ax.set_title(lab)
        axs[1].legend(frameon=False, fontsize=7, loc='lower right')
        savefig(fig, nm)


# ------------------------------------------------------------------ 4. scenario numbers
def scenarios(d):
    print('scenarios', time.time() - T0)
    c = 2022 + 5.5 / 12
    # window starts in January 2021, after the last Assemblée transcription break, so no segment step is needed
    x = d[d.source.isin(['assemblee', 'senat']) & (d.t >= 2021.0) & (d.t < 2024.5)].copy()
    x['A'] = (x.source == 'assemblee').astype(int); x['post'] = (x.t >= c).astype(int)
    m = smf.ols('g ~ A * post + C(lenbin) + C(theme)', x).fit(cov_type='cluster', cov_kwds={'groups': x.date})
    did = (float(m.params['A:post']), float(1.96 * m.bse['A:post']))
    m17 = None
    c17 = 2017 + 5.5 / 12
    y = d[d.source.isin(['assemblee', 'senat']) & (d.t >= c17 - 2.5) & (d.t < c17 + 2)].copy()
    y['A'] = (y.source == 'assemblee').astype(int); y['post'] = (y.t >= c17).astype(int)
    m17 = smf.ols('g ~ A * post + C(lenbin) + C(theme)', y).fit(cov_type='cluster', cov_kwds={'groups': y.date})
    did17 = (float(m17.params['A:post']), float(1.96 * m17.bse['A:post']))
    P = json.load(open(W / 'partis' / 'results.json'))
    opp = P['effet_opposition_intra_groupe']['assemblee']; opp_r = P['robustesse_sans_reactions_hostiles']['effet_opposition_intra_groupe']['assemblee']
    base_pre = float(x[(x.A == 1) & (x.post == 0)].g.mean()); base_post = float(x[(x.A == 1) & (x.post == 1)].g.mean())
    hl = R['persistence']['assemblee']['mois']
    # simulation: draws of the absolute-majority effect, the opposition effect; persistence from the 2022-2024 gap slope
    n = 20000; dd = rng.normal(did[0], did[1] / 1.96, n); oo = rng.normal(opp['effet_opp'], opp['ic'] / 1.96, n)
    sl = R['juin2022_pente_ecart_par_an']; ss = rng.normal(sl[0], sl[1] / 1.96, n)
    def q(v): return [float(np.percentile(v, 2.5)), float(np.percentile(v, 50)), float(np.percentile(v, 97.5))]
    sc = {
        'A_sans_majorite': {'hyp': "l'Assemblée élue en 2027 n'a pas de majorité absolue, comme en 2022-2024; l'effet mesuré en 2022 se reproduit",
                            'effet_pt': q(dd), 'effet_rel_pct': q(dd / base_pre * 100)},
        'B_majorite_retrouvee': {'hyp': "une majorité absolue revient; l'effet de 2022 s'inverse de façon symétrique (hypothèse non observée)",
                                 'effet_pt': q(-dd), 'effet_rel_pct': q(-dd / base_post * 100), 'repere_2017': did17},
        'C_groupe_passe_opposition': {'hyp': "un groupe passe de la majorité à l'opposition; effet moyen mesuré sur les groupes qui ont changé de camp depuis 2007",
                                      'effet_pt': q(oo), 'effet_rel_pct': q(oo / base_post * 100), 'robustesse_sans_reactions_hostiles': opp_r},
        'D_persistance_deux_ans': {'hyp': "l'écart Assemblée moins Sénat évolue au rythme mesuré de juillet 2022 à juin 2024 pendant deux ans",
                                   'effet_pt': q(dd + 2 * ss)},
    }
    R['scenarios'] = {'did_juin2022': did, 'did_juin2017': did17, 'base_assemblee_avant': base_pre, 'base_assemblee_apres': base_post,
                      'opposition': opp, 'opposition_robuste': opp_r, 'demi_vie_mois': hl['half_life'], 'demi_vie_ic': hl['half_life_ci'],
                      'cas': sc}


# ------------------------------------------------------------------ 5. generative AI marker words
MARK = {
    'en': {'marker': ['delve', 'delves', 'delving', 'underscore', 'underscores', 'underscoring', 'showcase', 'showcasing', 'intricate',
                      'pivotal', 'meticulous', 'meticulously', 'commendable', 'tapestry', 'realm', 'notably', 'garner', 'garnered',
                      'boasts', 'invaluable', 'multifaceted', 'testament', 'seamless', 'seamlessly', 'navigating', 'fostering', 'bolstering'],
           'control': ['people', 'country', 'bill', 'time', 'government', 'today', 'support', 'work', 'state', 'year', 'members', 'act']},
    'fr': {'marker': ['crucial', 'cruciale', 'cruciaux', 'crucialité', 'méticuleux', 'méticuleuse', 'méticuleusement', 'approfondie',
                      'souligne', 'soulignent', 'témoigne', 'incontournable', 'incontournables', 'pivot', 'fascinant', 'tapisserie',
                      'naviguer', 'multifacette', 'favoriser', 'renforcer', 'en outre', 'essentiel', 'essentielle', 'primordial', 'levier', 'leviers'],
           'control': ['gouvernement', 'loi', 'article', 'monsieur', 'projet', 'pays', 'travail', 'année', 'question', 'ministre', 'texte', 'amendement']},
}
GSRC = {'us_congress': 'en', 'senat': 'fr', 'assemblee': 'fr'}


def genai(con):
    print('genai', time.time() - T0)
    out = {}; yearly = {}
    for s, lang in GSRC.items():
        words = MARK[lang]['marker'] + MARK[lang]['control']
        cnt = ', '.join(f"len(regexp_extract_all(lt, '(?:^|[^\\pL])({w.replace(' ', '  ')})(?:[^\\pL]|$)')) AS \"w{i}\"" for i, w in enumerate(words))
        q = f"""SELECT date, year, sum(n_words) nw, {', '.join(f'sum("w{i}") AS "w{i}"' for i in range(len(words)))} FROM (
            SELECT date, year, n_words, {cnt} FROM (SELECT date, year, n_words, regexp_replace(lower(clean_text), '([^\\pL])', '\\1\\1', 'g') lt
            FROM '{CACHE}/train.parquet' WHERE source='{s}' AND year >= 2016 AND NOT is_video)) GROUP BY ALL"""
        x = con.execute(q).df(); x.columns = ['date', 'yr_', 'nw'] + words
        x['d'] = pd.to_datetime(x.date, errors='coerce'); x = x.dropna(subset=['d'])
        pre = x[(x.d >= '2020-01-01') & (x.d < '2022-11-30')]; post = x[x.d >= '2023-01-01']
        res = {}
        if len(post) < 20:
            out[s] = {'note': 'pas de période après ChatGPT'}; continue
        def rr(cols, pr, po):
            a = pr[cols].sum(axis=1).sum() / pr.nw.sum(); b = po[cols].sum(axis=1).sum() / po.nw.sum()
            return b / a if a > 0 else np.nan
        def boot(cols, nrep=1000):    # bootstrap of sitting days within each period
            v = []
            for _ in range(nrep):
                pr = pre.iloc[rng.integers(0, len(pre), len(pre))]; po = post.iloc[rng.integers(0, len(post), len(post))]
                v.append(rr(cols, pr, po))
            return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
        mk, ct = MARK[lang]['marker'], MARK[lang]['control']
        for w in words:
            res[w] = {'type': 'marqueur' if w in mk else 'témoin', 'pre_pm': float(pre[w].sum() / pre.nw.sum() * 1e6),
                      'post_pm': float(post[w].sum() / post.nw.sum() * 1e6), 'rr': float(rr([w], pre, post)), 'ci': boot([w], 300),
                      'n_pre': int(pre[w].sum()), 'n_post': int(post[w].sum())}
        # pooled ratio of markers divided by pooled ratio of controls, with the same day bootstrap
        def ratio(pr, po): return rr(mk, pr, po) / rr(ct, pr, po)
        v = []
        for _ in range(1000):
            pr = pre.iloc[rng.integers(0, len(pre), len(pre))]; po = post.iloc[rng.integers(0, len(post), len(post))]; v.append(ratio(pr, po))
        mk_up = [w for w in mk if res[w]['ci'][0] > 1]; ct_up = [w for w in ct if res[w]['ci'][0] > 1]
        # placebo: same comparison three years earlier (2017-2019 vs 2020-2022), no ChatGPT yet
        p0 = x[(x.d >= '2016-01-01') & (x.d < '2019-11-30')]; p1 = x[(x.d >= '2020-01-01') & (x.d < '2022-11-30')]
        out[s] = {'mots': res, 'rr_marqueurs': float(rr(mk, pre, post)), 'rr_marqueurs_ci': boot(mk),
                  'rr_temoins': float(rr(ct, pre, post)), 'rr_temoins_ci': boot(ct),
                  'rapport': float(ratio(pre, post)), 'rapport_ci': [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                  'placebo_rapport': float(ratio(p0, p1)) if len(p0) > 20 else None,
                  'rapport_2024_plus': float(ratio(pre, x[x.d >= '2024-01-01'])) if (x.d >= '2024-01-01').sum() > 20 else None,
                  'n_marqueurs_hausse': len(mk_up), 'n_marqueurs': len(mk), 'marqueurs_hausse': mk_up,
                  'n_temoins_hausse': len(ct_up), 'n_temoins': len(ct),
                  'jours_avant': int(len(pre)), 'jours_apres': int(len(post)), 'mots_apres': int(post.nw.sum()), 'fin': str(x.d.max().date())}
        yy = x.groupby('yr_')[mk + ct + ['nw']].sum()
        yearly[s] = {'marqueurs': (yy[mk].sum(axis=1) / yy.nw * 1e6).to_dict(), 'temoins': (yy[ct].sum(axis=1) / yy.nw * 1e6).to_dict()}
    out['hors_periode'] = {'uk_commons': 'données jusqu\'en 2019', 'italia': 'données jusqu\'en septembre 2022'}
    R['genai'] = out; R['genai_annuel'] = yearly
    fig, axs = plt.subplots(1, 3, figsize=(12, 3))
    for ax, s in zip(axs, GSRC):
        if s not in yearly: continue
        mk = pd.Series(yearly[s]['marqueurs']); ct = pd.Series(yearly[s]['temoins'])
        ax.plot(mk.index, mk / mk.loc[2020:2022].mean(), color='#d6402a', marker='o', ms=3, label='marqueurs')
        ax.plot(ct.index, ct / ct.loc[2020:2022].mean(), color='#888', marker='o', ms=3, label='témoins')
        ax.axvline(2022.9, color='k', ls='--', lw=.8); ax.set_title(NAME[s]); ax.set_ylabel('fréquence, base 2020-2022 = 1')
    axs[0].legend(frameon=False, fontsize=7)
    savefig(fig, 'g1_genai')


# ------------------------------------------------------------------ HTML page
def build_html(R):
    def img(n): return f'<img alt="" src="data:image/png;base64,{base64.b64encode(open(F / f"{n}.png", "rb").read()).decode()}">'
    def f(x, k=2): return ('−' if x < 0 else '') + f'{abs(x):.{k}f}'.replace('.', ',')
    def pm(x, k=2): return ('+' if x >= 0 else '') + f(x, k)
    def tab(head, rows): return '<table><tr>' + ''.join(f'<th>{h}</th>' for h in head) + '</tr>' + ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows) + '</table>'
    D = R['diffusion']; T = pd.DataFrame(D['tests']); Pz = R['persistence']; S = R['scenarios']; G = R['genai']
    H = pd.DataFrame(R['horizon']); sc = S['cas']
    q95 = T[T.period == 'Q'].null95_lead.median(); m95 = T[T.period == 'M'].null95_lead.median()
    did = S['did_juin2022']; sl = R['juin2022_pente_ecart_par_an']; b21 = R['juin2022_did_2021_base']
    A, B, Cc = sc['A_sans_majorite'], sc['B_majorite_retrouvee'], sc['C_groupe_passe_opposition']
    hl = {s: Pz[s]['mois'] for s in SRC}
    h08 = H[H.window == '2008-2019']; dg = h08[h08.theme == 'digital'].set_index('source')
    dig_up = [s for s in dg.index if dg.loc[s, 'att_slope'] > 0 and dg.loc[s, 'att_q'] < .05]
    gc, gs, ga = G['us_congress'], G['senat'], G['assemblee']
    find = [
        f"Pas de contagion mesurable entre parlements: sur {D['n_tests']} couples (deux chambres, un thème, colère ou attention), aucune avance d'une chambre sur une autre ne résiste à la correction pour tests multiples; les seuls liens solides sont simultanés, entre Assemblée et Sénat, sur le même agenda (finances, économie, immigration, Europe). Suivre l'Italie ou les États-Unis ne donne donc pas d'avance sur la France.",
        f"Un pic de colère s'éteint en moins d'un mois dans les cinq chambres (demi-vie à l'Assemblée {f(hl['assemblee']['half_life'], 1)} mois, borne haute {f(hl['assemblee']['half_life_ci'][1], 1)}), mais un changement de configuration dure: après juin 2022, l'écart Assemblée moins Sénat reste au même niveau pendant deux ans (pente {pm(sl[0])} ± {f(sl[1])} point par an). Le niveau de colère suit les institutions, pas un emballement.",
        f"Scénario 2027, conditionnel: si l'Assemblée élue n'a pas de majorité absolue, attendre environ {pm(A['effet_pt'][1])} point de mots de colère par rapport au Sénat (IC 95 % {f(A['effet_pt'][0])} à {f(A['effet_pt'][2])}), soit {pm(A['effet_rel_pct'][1], 0)} % ({f(A['effet_rel_pct'][0], 0)} à {f(A['effet_rel_pct'][2], 0)} %); un groupe qui passe dans l'opposition ajoute {pm(Cc['effet_pt'][1])} point ({f(Cc['effet_pt'][0])} à {f(Cc['effet_pt'][2])}) à son propre discours.",
        f"Le numérique est le thème dont l'attention monte dans le plus de parlements à la fois en 2008-2019 ({len(dig_up)} chambres sur 5: {', '.join(NAME[s] for s in dig_up)}; au Sénat {pm(dg.loc['senat', 'att_slope'])} point de part des interventions par décennie, pour une part moyenne de {f(dg.loc['senat', 'att_mean'])} %, soit un doublement), sans hausse de colère associée; l'immigration suit, aux Commons et au Congrès seulement.",
        f"Les mots typiques des textes rédigés par une intelligence artificielle générative montent au Congrès américain après ChatGPT (fréquence multipliée par {f(gc['rapport'])}, IC 95 % {f(gc['rapport_ci'][0])} à {f(gc['rapport_ci'][1])}, contre {f(gc['placebo_rapport'])} sur la période test sans ChatGPT); au Sénat le signal est faible ({f(gs['rapport'])}, IC {f(gs['rapport_ci'][0])} à {f(gs['rapport_ci'][1])}, période test {f(gs['placebo_rapport'])}), à l'Assemblée il est absent jusqu'en juin 2024 ({f(ga['rapport'])}, IC {f(ga['rapport_ci'][0])} à {f(ga['rapport_ci'][1])}).",
    ]
    # ---- section 1 tables
    T['lien'] = [f"{NAME[a]} → {NAME[b]}" for a, b in zip(T.a, T.b)]
    def lagtxt(k, per): return f"{pm(k * (1 if per == 'M' else 3), 0)} mois"
    top = T.sort_values('p_lead').head(12)
    t1 = tab(['thème', 'mesure', 'chambres (A → B)', 'décalage le plus fort hors 0', 'corrélation (IC 95 %)', 'p brut', 'q corrigé', 'Granger A→B / B→A (q)'],
             [[TNAME[r.theme], 'colère' if r.metric == 'anger' else 'attention', r.lien, lagtxt(r.lead_lag, r.period),
               f"{f(r.r_best)} ({f(r.ci[0])} à {f(r.ci[1])})" if r.best_lag == r.lead_lag else f"{f(r.r_best)} au décalage {lagtxt(r.best_lag, r.period)}",
               f(r.p_lead, 3), f(r.q_lead, 2),
               (f"{f(r.granger_q['a_vers_b'], 2)} / {f(r.granger_q['b_vers_a'], 2)}" if isinstance(r.get('granger_q'), dict) else '')] for _, r in top.iterrows()])
    sim = T[T.q < .05]
    t1b = tab(['thème', 'mesure', 'chambres', 'décalage', 'corrélation (IC 95 %)', 'q corrigé'],
              [[TNAME[r.theme], 'colère' if r.metric == 'anger' else 'attention', r.lien, lagtxt(r.best_lag, r.period),
                f"{f(r.r_best)} ({f(r.ci[0])} à {f(r.ci[1])})", f(r.q, 3)] for _, r in sim.iterrows()])
    # ---- section 2 tables
    t2 = tab(['chambre', 'mois observés', 'autocorrélation mesurée', 'part du signal (fiabilité)', 'autocorrélation corrigée (IC 95 %)', 'demi-vie (mois)', 'demi-vie hebdomadaire (mois)', 'chocs hauts'],
             [[NAME[s], Pz[s]['mois']['n_periods'], f(Pz[s]['mois']['rho_obs']), f(Pz[s]['mois']['reliability']),
               f"{f(Pz[s]['mois']['rho'])} ({f(Pz[s]['mois']['rho_ci'][0])} à {f(Pz[s]['mois']['rho_ci'][1])})",
               f"{f(Pz[s]['mois']['half_life'], 1)} (au plus {f(Pz[s]['mois']['half_life_ci'][1], 1)})",
               f"{f(Pz[s]['semaine']['half_life'] * 7 / 30.4, 2)} (au plus {f(Pz[s]['semaine']['half_life_ci'][1] * 7 / 30.4, 2)})",
               Pz[s]['lp']['haut']['n_chocs']] for s in SRC])
    t2b = tab(['semestre', 'Assemblée (%)', 'Sénat (%)', 'écart (point)', 'IC 95 %'],
              [[r['semestre'], f(r['assemblee']), f(r['senat']), pm(r['ecart']), f"± {f(r['ecart_ic'] if 'ecart_ic' in r else r['ic'])}"] for r in R['juin2022_semestres']])
    sn = R['senat_2024_2026']
    # ---- section 3 tables
    def rank(win):
        x = H[H.window == win]; rows = []
        for th in THEMES:
            y = x[x.theme == th].set_index('source')
            def cellv(met, s):
                if s not in y.index: return '<span class="mute">n.d.</span>'
                v, ci, q = y.loc[s, f'{met}_slope'], y.loc[s, f'{met}_ci'], y.loc[s, f'{met}_q']
                cls = 'up' if (q < .05 and v > 0) else 'down' if (q < .05 and v < 0) else 'mute'
                return f'<span class="{cls}">{pm(v)} ± {f(ci)}</span>'
            fl = R['horizon_flags'][f'{win}|{th}']
            rows.append([TNAME[th]] + [cellv('att', s) for s in SRC] + [cellv('anger', s) for s in SRC] + [len(fl['att_up']), len(fl['anger_up'])])
        rows.sort(key=lambda r: (-r[-2] - r[-1]))
        return tab(['thème'] + [f'attention {NAME[s]}' for s in SRC] + [f'colère {NAME[s]}' for s in SRC] + ['hausses attention', 'hausses colère'], rows)
    # ---- section 4
    t4 = tab(['scénario (hypothèse)', 'effet attendu (point de % des mots)', 'en relatif'],
             [[f"<b>{k.split('_', 1)[1].replace('_', ' ')}</b>: {v['hyp']}", f"{pm(v['effet_pt'][1])} ({f(v['effet_pt'][0])} à {f(v['effet_pt'][2])})",
               (f"{pm(v['effet_rel_pct'][1], 0)} % ({f(v['effet_rel_pct'][0], 0)} à {f(v['effet_rel_pct'][2], 0)} %)" if v.get('effet_rel_pct') else '')] for k, v in sc.items()])
    # ---- section 5
    def gtab(s):
        g = G[s]; ws = sorted([w for w, v in g['mots'].items() if v['n_pre'] + v['n_post'] >= 8], key=lambda w: -g['mots'][w]['rr'])
        return tab(['mot', 'type', 'par million de mots, avant', 'après', 'rapport (IC 95 %)'],
                   [[w, g['mots'][w]['type'], f(g['mots'][w]['pre_pm'], 1), f(g['mots'][w]['post_pm'], 1),
                     f"{f(g['mots'][w]['rr'])} ({f(g['mots'][w]['ci'][0])} à {f(g['mots'][w]['ci'][1])})"] for w in ws])
    t5 = tab(['chambre', 'jours avant / après', 'marqueurs', 'témoins', 'marqueurs ÷ témoins (IC 95 %)', 'même calcul sans ChatGPT (2016-2019 contre 2020-2022)', 'à partir de 2024'],
             [[NAME[s], f"{G[s]['jours_avant']} / {G[s]['jours_apres']}", f"{f(G[s]['rr_marqueurs'])} ({f(G[s]['rr_marqueurs_ci'][0])} à {f(G[s]['rr_marqueurs_ci'][1])})",
               f"{f(G[s]['rr_temoins'])} ({f(G[s]['rr_temoins_ci'][0])} à {f(G[s]['rr_temoins_ci'][1])})",
               f"<b>{f(G[s]['rapport'])}</b> ({f(G[s]['rapport_ci'][0])} à {f(G[s]['rapport_ci'][1])})", f(G[s]['placebo_rapport']),
               f(G[s]['rapport_2024_plus']) if G[s].get('rapport_2024_plus') else ''] for s in GSRC])
    page = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Prospective parlementaire CAPS</title><style>
:root{{--bg:#fbfaf7;--fg:#1d1d1f;--mute:#6b6b70;--line:#e2e0da;--card:#fff;--up:#b3261e;--down:#1f5fbf;--acc:#3c65c7}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#151517;--fg:#ececee;--mute:#9a9aa0;--line:#2e2e33;--card:#1d1d20;--up:#ff7b72;--down:#79a8ff;--acc:#8fb0ff}}}}
:root[data-theme="dark"]{{--bg:#151517;--fg:#ececee;--mute:#9a9aa0;--line:#2e2e33;--card:#1d1d20;--up:#ff7b72;--down:#79a8ff;--acc:#8fb0ff}}
body{{background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,system-ui,Segoe UI,sans-serif;margin:0;padding:0 16px}}
main{{max-width:1040px;margin:32px auto 80px}} h1{{font-size:26px;margin:0 0 4px}} h2{{font-size:19px;margin:44px 0 8px;border-top:1px solid var(--line);padding-top:20px}}
.sub{{color:var(--mute);margin:0 0 22px}} ol.find li{{margin:0 0 10px}} ol.find{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 16px 8px 36px}}
img{{max-width:100%;background:#fff;border-radius:6px;margin:10px 0}} .tw{{overflow-x:auto}}
table{{border-collapse:collapse;font-size:12.5px;margin:10px 0;min-width:560px}} th,td{{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}} th{{color:var(--mute);font-weight:600}}
.up{{color:var(--up);font-weight:600}} .down{{color:var(--down);font-weight:600}} .mute{{color:var(--mute)}} .note{{color:var(--mute);font-size:13px}}
details{{margin:8px 0}} summary{{cursor:pointer;color:var(--acc)}}
</style></head><body><main>
<h1>Prospective parlementaire</h1>
<p class="sub">Pour l'analyste du Centre d'analyse, de prévision et de stratégie (CAPS) du ministère de l'Europe et des Affaires étrangères. Tendances et scénarios conditionnels, pas d'alerte précoce. Signal calculé uniquement sur les données de la compétition (Assemblée jusqu'au 7 juin 2024, Sénat jusqu'en juin 2026, Commons jusqu'en 2019, Congrès américain jusqu'en 2024, Camera italienne jusqu'en septembre 2022). Hi!ckathon, 29 novembre 2026.</p>
<ol class="find">{''.join(f'<li>{x}</li>' for x in find)}</ol>
<p class="note">Colère: part des mots à valence négative et à forte activation (lexique NRC du National Research Council Canada, colonne ctx_negative_high_arousal_fraction), en % des mots; un point = un mot de colère de plus pour cent mots. Attention: part des interventions substantielles classées dans le thème (dictionnaire officiel à 10 thèmes). Interventions substantielles: plus de 5 mots, pas de vidéo, pas de procédure, au moins un mot du lexique. IC: intervalle de confiance à 95 %. q: probabilité corrigée pour tests multiples (méthode de Benjamini et Hochberg, qui contrôle la part de fausses découvertes); seuil 0,05. Ruptures de transcription connues (Assemblée 2014, 2017, 2020, 2021; Italie 2018) traitées par des marches de niveau: on compare à l'intérieur de chaque segment.</p>

<h2>1. Diffusion entre pays</h2>
<p>Question: un thème qui chauffe dans un parlement précède-t-il le même thème ailleurs?</p>
<p>Méthode. Pour chaque chambre et chaque thème, série de la colère et de l'attention. On retire la tendance linéaire, la saison (mois ou trimestre) et les ruptures de transcription. Les thèmes sont trop rares par mois: on travaille par trimestre (décalages de −4 à +4 trimestres, soit −12 à +12 mois); tous thèmes confondus, par mois (−12 à +12). Corrélation croisée: corrélation entre la série A au temps t et la série B au temps t + décalage; un décalage positif veut dire que A précède B. Test: on compare la plus forte corrélation à celle obtenue sur 2 000 séries B brouillées qui gardent leur rythme propre (même spectre, phases tirées au hasard). Intervalle par bootstrap par blocs (rééchantillonnage de blocs de 12 mois). Granger: test qui demande si le passé de A améliore la prévision de B au-delà du passé de B.</p>
<p><b>Résultat.</b> {D['n_tests']} couples testés. {D['n_sig_lead_p']} montrent une avance avant correction, <b>0 après correction</b>. Les {D['n_sig_q']} liens qui résistent sont simultanés (décalage 0), tous entre Assemblée et Sénat: c'est le même agenda national, pas une diffusion. Tous thèmes confondus, aucune paire de chambres n'est liée. Les tests de Granger significatifs ({D['n_granger_q']}) portent sur des couples déjà présélectionnés: ils sont exploratoires.</p>
<p class="note">Puissance: avec 50 à 70 trimestres, une corrélation doit dépasser environ {f(q95)} pour être détectable (série trimestrielle) et {f(m95)} (série mensuelle). Une diffusion plus faible n'est pas exclue. Le résultat nul dit: pas de diffusion forte et régulière.</p>
{img('d1_ccf_all')}
<p class="note">Corrélations croisées mensuelles de la colère, tous thèmes; barre rouge: décalage 0. q: probabilité corrigée.</p>
<div class="tw">{t1}</div><p class="note">Les 12 couples avec la plus forte avance hors décalage 0, avant correction. Un « Granger » à q &lt; 0,05 sans q corrigé de corrélation est fragile.</p>
<div class="tw">{t1b}</div><p class="note">Liens qui résistent à la correction (tous décalages compris).</p>

<h2>2. Persistance des chocs de colère</h2>
<p>Méthode. Colère mensuelle et hebdomadaire de chaque chambre, corrigée de la composition (longueur et thème des interventions), sans tendance, saison ni rupture. Autocorrélation d'ordre 1 (modèle AR(1), autorégressif: la part d'un écart du mois qui reste le mois suivant). Le bruit d'échantillonnage écrase cette autocorrélation: on la corrige par la fiabilité (part de la variance qui n'est pas du bruit d'échantillonnage). Demi-vie: temps pour qu'un écart perde la moitié de sa taille. Projections locales: réponse moyenne, mois par mois, après un mois de colère très haute (plus de 2 écarts types).</p>
<p><b>Résultat.</b> Partout, un mois très en colère est suivi d'un mois normal. Demi-vie inférieure à un mois dans les cinq chambres. Rien ne montre au niveau mensuel la boucle « la colère engendre la colère » décrite par Algan et coauteurs; leur mécanisme agit peut-être à l'intérieur d'une séance ou sur les électeurs, que ces données ne mesurent pas.</p>
<div class="tw">{t2}</div>
{img('p1_persistence')}
<p><b>Juin 2022.</b> L'Assemblée perd sa majorité absolue. Écart Assemblée moins Sénat, colère corrigée de la composition: {pm(b21[2])} point de janvier 2021 à mai 2022, {pm(b21[3])} de juillet 2022 à juin 2024 (double différence {pm(b21[0])} ± {f(b21[1])}). Double différence: hausse de l'Assemblée moins hausse du Sénat, qui sert de témoin. Pente de l'écart après juin 2022: {pm(sl[0])} ± {f(sl[1])} point par an, donc pas de reflux mesurable. Le saut a tenu jusqu'à la dissolution. Le Sénat seul, juillet 2024 à juin 2026 contre les deux années d'avant: {pm(sn['ecart'])} ± {f(sn['ic'])} point, pas de hausse nette.</p>
<div class="tw">{t2b}</div>
<p class="note">Lecture: un choc passe vite, une configuration institutionnelle reste. La hausse de 2022 n'est pas un choc qui s'use; c'est un nouveau régime.</p>

<h2>3. Veille des thèmes (horizon scanning)</h2>
<p>Méthode. Pente par décennie, par chambre et par thème. Colère: régression des interventions sur le temps, à longueur et segment de transcription fixés, erreurs types groupées par mois. Attention: régression de la part mensuelle sur le temps, à saison et segment fixés, erreurs types robustes à l'autocorrélation (Newey et West, 12 mois). Correction pour tests multiples sur les 49 ou 50 pentes de chaque fenêtre. En rouge: hausse significative après correction; en bleu: baisse.</p>
<p><b>Résultat, fenêtre commune 2008-2019.</b> Le numérique monte en attention dans {len(dig_up)} chambres sur 5. L'immigration monte en attention aux Commons et au Congrès. La colère sur la santé monte aux Commons et au Congrès. En France, seul le numérique au Sénat monte nettement; à l'Assemblée aucune pente n'est nette, car les ruptures de transcription élargissent les intervalles.</p>
{img('h1_2008')}
<details open><summary>Tableau 2008-2019 (point par décennie ± IC 95 %)</summary><div class="tw">{rank('2008-2019')}</div></details>
<p><b>Toute la période.</b> L'attention monte dans au moins trois chambres pour le numérique, le climat et la défense. La colère monte au Sénat sur le social, l'Europe et le numérique, et au Congrès sur cinq thèmes sur neuf (finances, immigration, climat, santé, institutions).</p>
{img('h2_full')}
<details><summary>Tableau toute la période</summary><div class="tw">{rank('toute la période')}</div></details>

<h2>4. Scénarios conditionnels pour la France en 2027</h2>
<p>Briques mesurées. (a) Perte de majorité absolue: double différence Assemblée contre Sénat en juin 2022, fenêtre janvier 2021 à juin 2024 (après la dernière rupture de transcription), à longueur et thème fixés, erreurs groupées par jour de séance: {pm(did[0])} ± {f(did[1])} point. Repère: en juin 2017, nouvelle majorité absolue, {pm(S['did_juin2017'][0])} ± {f(S['did_juin2017'][1])}. (b) Effet opposition, même groupe, Assemblée: {pm(S['opposition']['effet_opp'])} ± {f(S['opposition']['ic'])} point ({S['opposition']['groupes_qui_changent']} groupes changent de camp; sans les lignes à réactions hostiles {pm(S['opposition_robuste']['effet_opp'])} ± {f(S['opposition_robuste']['ic'])}). (c) Persistance: demi-vie des chocs inférieure à un mois, saut de 2022 stable sur deux ans. Base de colère à l'Assemblée: {f(S['base_assemblee_avant'])} % des mots avant juin 2022, {f(S['base_assemblee_apres'])} % après.</p>
<div class="tw">{t4}</div>
<p><b>En clair, pour une note.</b></p>
<ul>
<li>Si l'Assemblée élue en 2027 n'a pas de majorité absolue, attendre un discours plus en colère qu'au Sénat d'environ {f(A['effet_rel_pct'][1], 0)} % (entre {f(A['effet_rel_pct'][0], 0)} et {f(A['effet_rel_pct'][2], 0)} %), dès les premiers mois et pour toute la législature.</li>
<li>Si une majorité absolue revient, la baisse n'est pas garantie: elle suppose que l'effet est réversible, ce que les données ne montrent pas (2017 n'a rien changé).</li>
<li>Un groupe qui passe dans l'opposition parle avec environ {f(Cc['effet_rel_pct'][1], 0)} % de mots de colère en plus (entre {f(Cc['effet_rel_pct'][0], 0)} et {f(Cc['effet_rel_pct'][2], 0)} %).</li>
<li>Un événement isolé (motion de censure, crise d'un mois) ne change pas le niveau de fond: il s'éteint en moins d'un mois.</li>
</ul>
<p class="note">Conditionnel: ces chiffres supposent que 2027 ressemble à 2022 (mêmes règles, même mode de transcription, même lexique). Ils mesurent des mots, pas des votes ni des crises: les tests antérieurs ont montré que la colère n'annonce ni les crises, ni les marchés, ni le sort des textes.</p>

<h2>5. Marqueurs d'intelligence artificielle générative</h2>
<p>Méthode. Liste fixée à l'avance de mots surreprésentés dans les textes produits par les grands modèles de langage (en anglais: delve, pivotal, testament, fostering, commendable...; en français: crucial, témoigne, incontournable, levier, méticuleux...), et liste de mots témoins courants (people, bill, gouvernement, loi...). Fréquence par million de mots, avant (janvier 2020 à novembre 2022) et après (à partir de janvier 2023) la sortie de ChatGPT (30 novembre 2022). Rapport de fréquences, intervalle par bootstrap des jours de séance. Période test: même calcul de 2016-2019 à 2020-2022, quand ChatGPT n'existait pas. Commons (fin 2019) et Camera (fin septembre 2022) sont hors période.</p>
<div class="tw">{t5}</div>
{img('g1_genai')}
<p><b>Résultat.</b> Congrès américain: hausse nette, surtout en 2024 (pivotal, testament, fostering, commendable, navigating). Sénat: hausse faible et en partie déjà présente avant ChatGPT; elle grandit en 2025. Assemblée: rien de net jusqu'en juin 2024.</p>
<details><summary>Détail par mot, Congrès</summary><div class="tw">{gtab('us_congress')}</div></details>
<details><summary>Détail par mot, Sénat</summary><div class="tw">{gtab('senat')}</div></details>
<details><summary>Détail par mot, Assemblée</summary><div class="tw">{gtab('assemblee')}</div></details>

<h2>Ce qui reste incertain</h2>
<ul>
<li>Seules 23 % des interventions reçoivent un thème; les séries par thème sont courtes (50 à 70 trimestres), donc une diffusion faible peut échapper au test.</li>
<li>Les données Assemblée s'arrêtent le 7 juin 2024: la législature issue de la dissolution n'est pas observée.</li>
<li>Le scénario « majorité retrouvée » repose sur une symétrie jamais observée. L'effet opposition repose sur {S['opposition']['groupes_qui_changent']} groupes seulement.</li>
<li>La demi-vie corrigée dépend de la fiabilité estimée (0,4 à 0,8); la borne haute à l'Assemblée atteint {f(hl['assemblee']['half_life_ci'][1], 1)} mois.</li>
<li>La liste de mots français n'a pas de référence publiée équivalente à l'anglais; les effectifs par mot sont petits. Le Congrès montre en 2023 une rupture sur les interventions courtes, sans effet sur les fréquences de mots.</li>
<li>Les jeux de données sont des échantillons (environ 217 000 lignes par chambre).</li>
</ul>
<p class="note">Fichiers: prospective.py (calcul), results.json (tous les chiffres).</p>
</main></body></html>"""
    (O / 'prospective.html').write_text(page)
    R['constats'] = find; json.dump(R, open(O / 'results.json', 'w'), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('html', len(page))


if __name__ == '__main__':
    if 'html' not in sys.argv[1:]: compute()
    if 'nohtml' not in sys.argv[1:]: build_html(json.load(open(O / 'results.json')))
