"""Parliamentary tension vs sovereign spreads (OAT-Bund, BTP-Bund 10 years). Monthly. Writes results.json, fig/*.png.
Run: python -I spreads.py   (reads ../cache/*.parquet read-only, data/*.csv|xlsx downloaded from official sources, see SOURCES.md)
Substantive rows = same rule as trends.py: n_words > 5, not video, category not chair_procedural/formula_opinion/placeholder, at least one NRC hit.
Volatility proxy = |monthly change| of the monthly-average spread (no free official daily series for FR and IT without an API key)."""
import json, pathlib
import duckdb, numpy as np, pandas as pd
import statsmodels.api as sm
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

W = pathlib.Path('/Users/magloireguillet/Downloads/hackathon/eda-v2'); S = W / 'spreads'; D = S / 'data'; F = S / 'fig'
F.mkdir(exist_ok=True)
RNG = np.random.default_rng(7); NPERM = 1000; MINROWS = 100; HAC = 3
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .25})
R = {}

# ---------------------------------------------------------------- market data
def ecb(c):
    d = pd.read_csv(D / f'ecb_irs_{c}.csv', usecols=['TIME_PERIOD', 'OBS_VALUE'])
    return d.set_index(pd.PeriodIndex(d.TIME_PERIOD, freq='M')).OBS_VALUE.astype(float)
y = pd.DataFrame({c: ecb(c) for c in ('FR', 'DE', 'IT')})
sp = pd.DataFrame({'FR': (y.FR - y.DE) * 100, 'IT': (y.IT - y.DE) * 100})  # basis points
fred = {c: pd.read_csv(D / f'fred_IRLTLT01{c}M156N.csv') for c in ('FR', 'DE', 'IT')}
fred = pd.DataFrame({c: v.set_index(pd.PeriodIndex(v.observation_date, freq='M')).iloc[:, 1].astype(float) for c, v in fred.items()})
chk = {c: float(((fred[c] - fred.DE) * 100 - sp[c]).abs().loc['1999':].max()) for c in ('FR', 'IT')}
R['fred_vs_ecb_max_abs_diff_bp'] = chk

epu = pd.read_excel(D / 'Europe_Policy_Uncertainty_Data.xlsx', sheet_name=0).dropna(subset=['Month'])
epu = epu.set_index(pd.PeriodIndex.from_fields(year=epu.Year.astype(int), month=epu.Month.astype(int), freq='M'))
EPU = {'FR': np.log(epu.France_News_Index.astype(float)), 'IT': np.log(epu.Italy_News_Index.astype(float))}

# ---------------------------------------------------------------- tension indices (DuckDB aggregation)
con = duckdb.connect(); con.execute("SET threads=8; SET memory_limit='8GB'")
SEL = """SELECT p.source, substr(p.date,1,7) AS ym, p.ctx_negative_high_arousal_fraction AS g, p.nrc_V_mean AS v, p.nrc_A_mean AS a"""
WH = """WHERE p.n_words > 5 AND NOT p.is_video AND t.category NOT IN ('chair_procedural','formula_opinion','placeholder')
        AND p.nrc_hit_count_log > 0 AND TRY_CAST(substr(p.date,6,2) AS INT) BETWEEN 1 AND 12"""
m = con.execute(f"""SELECT source, ym, count(*) n, avg(g) g, avg(v) v, avg(a) a FROM (
    {SEL} FROM '{W}/cache/train.parquet' p JOIN '{W}/cache/train_tags.parquet' t USING (id) {WH} AND p.source IN ('assemblee','senat')
    UNION ALL {SEL} FROM '{W}/cache/italy.parquet' p JOIN '{W}/cache/italy_tags.parquet' t USING (id) {WH}) GROUP BY ALL""").df()
m['ym'] = pd.PeriodIndex(m.ym, freq='M')
T = {s: d.set_index('ym').sort_index().drop(columns='source') for s, d in m.groupby('source')}
for s in T:
    T[s] = T[s].reindex(pd.period_range(T[s].index.min(), T[s].index.max(), freq='M'))
    T[s].loc[T[s].n < MINROWS, ['g', 'v', 'a']] = np.nan  # thin months (recess) dropped
    T[s]['logn'] = np.log(T[s].n)
R['tension_coverage'] = {s: {'first': str(d.index.min()), 'last': str(d.index.max()), 'months_used': int(d.g.notna().sum()),
                             'median_rows_per_month': float(d.n.median())} for s, d in T.items()}
NAME = {'assemblee': 'Assemblée', 'senat': 'Sénat', 'fr_both': 'France (2 chambres)', 'italia': 'Camera (Italie)'}
XN = {'g': 'colère', 'v': 'valence', 'a': 'activation', 'logn': 'volume'}

def anomaly(x):
    """Remove year means and calendar-month means (absorbs transcription breaks, trends and recess seasonality)."""
    x = x.copy(); d = pd.DataFrame({'x': x, 'yr': x.index.year, 'mo': x.index.month}).dropna()
    for _ in range(5):
        d['x'] -= d.groupby('yr').x.transform('mean'); d['x'] -= d.groupby('mo').x.transform('mean')
    return d.x.reindex(x.index)

def z(x): return (x - x.mean()) / x.std()

# both chambers: mean of standardized anomalies where both exist (Assemblée ends June 2024)
both = {}
for k in XN:
    A, B = z(anomaly(T['assemblee'][k])), z(anomaly(T['senat'][k]))
    both[k] = pd.concat([A, B], axis=1).dropna().mean(axis=1)
X = {}
for s in ('assemblee', 'senat', 'italia'):
    for k in XN:
        X[(s, k, 'anom')] = anomaly(T[s][k]); X[(s, k, 'diff')] = T[s][k].diff()
for k in XN:
    X[('fr_both', k, 'anom')] = both[k]; X[('fr_both', k, 'diff')] = both[k].reindex(pd.period_range(both[k].index.min(), both[k].index.max(), freq='M')).diff()
CTRY = {'assemblee': 'FR', 'senat': 'FR', 'fr_both': 'FR', 'italia': 'IT'}
Y = {}
for c in ('FR', 'IT'):
    Y[(c, 'level')] = anomaly(sp[c]); Y[(c, 'change')] = sp[c].diff(); Y[(c, 'vol')] = sp[c].diff().abs()
    Y[(c, 'vol3')] = sp[c].diff().rolling(3).std()
YN = {'level': 'niveau (anomalie)', 'change': 'variation', 'vol': 'volatilité |Δ|', 'vol3': 'volatilité (écart type 3 mois)'}

# ---------------------------------------------------------------- correlations with Newey-West CI and within-year placebo
def nw_corr(x, yv):
    d = pd.concat([x, yv], axis=1, keys=['x', 'y']).dropna()
    if len(d) < 30: return None
    zx, zy = z(d.x), z(d.y)
    f = sm.OLS(zy.values, sm.add_constant(zx.values)).fit(cov_type='HAC', cov_kwds={'maxlags': HAC})
    return d, float(f.params[1]), float(f.bse[1]), float(f.pvalues[1])

def placebo(d, r_obs):
    yr = d.index.year.values; xs = d.x.values.copy(); ys = z(d.y).values; out = np.empty(NPERM)
    groups = [np.where(yr == u)[0] for u in np.unique(yr)]
    for i in range(NPERM):
        xp = xs.copy()
        for g_ in groups: xp[g_] = xs[RNG.permutation(g_)]
        out[i] = np.corrcoef(xp, ys)[0, 1]
    return float((np.abs(out) >= abs(r_obs)).mean()), float(np.quantile(np.abs(out), .95))

rows = []
for (s, k, tf), x in X.items():
    c = CTRY[s]
    for yk in YN:
        for L in range(-3, 4):
            res = nw_corr(x, Y[(c, yk)].shift(-L))  # L > 0: tension at t vs market at t+L (tension leads)
            if res is None: continue
            d, r, se, p = res
            pp, band = placebo(d, r) if L in (0, 1) else (np.nan, np.nan)
            rows.append(dict(src=s, x=k, tf=tf, y=yk, lag=L, n=len(d), r=r, lo=r - 1.96 * se, hi=r + 1.96 * se, p=p, p_placebo=pp, band95=band))
C = pd.DataFrame(rows)
# Benjamini-Hochberg over the whole grid
o = C.p.rank(method='first'); C['q_bh'] = (C.p * len(C) / o).sort_values(ascending=False).cummin().reindex(C.index).clip(upper=1)
R['grid'] = {'n_tests': len(C), 'n_p05': int((C.p < .05).sum()), 'expected_p05': round(.05 * len(C), 1), 'n_q10': int((C.q_bh < .10).sum())}
R['grid_by_y'] = C.groupby('y').apply(lambda d: {'n': len(d), 'p05': int((d.p < .05).sum())}).to_dict()
R['top'] = C.sort_values('p').head(15).round(4).to_dict('records')
# primary pre-stated tests: anger, volume -> volatility |Δ|, lag 0 and +1, anomaly
PRIM = C[(C.y == 'vol') & (C.tf == 'anom') & C.lag.isin([0, 1]) & C.x.isin(['g', 'a', 'v', 'logn'])].round(4)
R['primary'] = PRIM.to_dict('records')
C.round(5).to_csv(S / 'correlations.csv', index=False)

# power: minimum detectable |r| at 80 % power, 5 % two-sided, effective n (AR1 of both series)
def mde(s, c):
    d = pd.concat([X[(s, 'g', 'anom')], Y[(c, 'vol')]], axis=1).dropna()
    r1 = max(0., d.iloc[:, 0].autocorr() * d.iloc[:, 1].autocorr()); neff = len(d) * (1 - r1) / (1 + r1)
    return {'n': len(d), 'n_eff': round(neff, 1), 'mde_r': round(2.8 / np.sqrt(neff), 3)}
R['power'] = {s: mde(s, CTRY[s]) for s in ('assemblee', 'senat', 'fr_both', 'italia')}

# ---------------------------------------------------------------- EPU benchmark and incremental value
epur = []
for s in ('assemblee', 'senat', 'fr_both', 'italia'):
    c = CTRY[s]
    for k in XN:
        for yk in ('vol', 'change'):
            yv = Y[(c, yk)]
            d = pd.concat([z(anomaly(yv)) if yk == 'vol' else z(yv), z(anomaly(EPU[c])) if yk == 'vol' else z(EPU[c].diff()),
                           z(X[(s, k, 'anom' if yk == 'vol' else 'diff')]), (z(anomaly(yv)) if yk == 'vol' else z(yv)).shift(1)],
                          axis=1, keys=['y', 'epu', 'x', 'ylag']).dropna()
            if len(d) < 40: continue
            f0 = sm.OLS(d.y, sm.add_constant(d[['epu', 'ylag']])).fit(cov_type='HAC', cov_kwds={'maxlags': HAC})
            f1 = sm.OLS(d.y, sm.add_constant(d[['epu', 'x', 'ylag']])).fit(cov_type='HAC', cov_kwds={'maxlags': HAC})
            epur.append(dict(src=s, x=k, y=yk, n=len(d), b_epu=f1.params.epu, b_epu_lo=f1.params.epu - 1.96 * f1.bse.epu,
                             b_epu_hi=f1.params.epu + 1.96 * f1.bse.epu, p_epu=f1.pvalues.epu,
                             b_x=f1.params.x, b_x_lo=f1.params.x - 1.96 * f1.bse.x, b_x_hi=f1.params.x + 1.96 * f1.bse.x, p_x=f1.pvalues.x,
                             dr2=f1.rsquared - f0.rsquared, corr_x_epu=float(np.corrcoef(d.x, d.epu)[0, 1])))
E = pd.DataFrame(epur).round(4); R['epu'] = E.to_dict('records')
# EPU alone vs spread volatility (benchmark correlation)
R['epu_alone'] = {}
for c in ('FR', 'IT'):
    for yk in ('vol', 'change'):
        xx = anomaly(EPU[c]) if yk == 'vol' else EPU[c].diff()
        for per in (('1999-01', '2026-10'), ('2007-07', '2024-06') if c == 'FR' else ('2006-05', '2022-09')):
            res = nw_corr(xx.loc[per[0]:per[1]], Y[(c, yk)].loc[per[0]:per[1]])
            if res: R['epu_alone'][f'{c}|{yk}|{per[0]}..{per[1]}'] = dict(n=len(res[0]), r=round(res[1], 3), lo=round(res[1] - 1.96 * res[2], 3), hi=round(res[1] + 1.96 * res[2], 3), p=round(res[3], 4))

# ---------------------------------------------------------------- event windows
EV = {'FR': [('2024-06', 'dissolution'), ('2024-12', 'censure Barnier'), ('2025-09', 'chute Bayrou')],
      'IT': [('2011-07', 'contagion été 2011'), ('2011-11', 'démission Berlusconi'), ('2018-05', 'gouvernement Mouvement 5 étoiles (M5S) et Ligue'),
             ('2018-10', 'budget contre la Commission')]}
evr = []
for c, lst in EV.items():
    s = 'senat' if c == 'FR' else 'italia'; tt = T[s]
    for mo, lab in lst:
        p = pd.Period(mo, 'M'); w = [p + i for i in range(-12, 13) if abs(i) > 1]
        out = {'pays': c, 'mois': mo, 'evenement': lab, 'source': s, 'spread_bp': round(float(sp[c].get(p, np.nan)), 1),
               'd_spread_bp': round(float(sp[c].diff().get(p, np.nan)), 1)}
        dv = sp[c].diff().abs(); out['vol_z'] = round(float((dv.get(p) - dv.reindex(w).mean()) / dv.reindex(w).std()), 2)
        for k in ('g', 'logn'):
            v0 = tt[k].get(p, np.nan); ref = tt[k].reindex(w).dropna()
            out[f'{k}_z'] = round(float((v0 - ref.mean()) / ref.std()), 2) if pd.notna(v0) and len(ref) > 6 else None
        out['rows'] = int(tt.n.get(p, 0)) if pd.notna(tt.n.get(p, np.nan)) else 0
        evr.append(out)
R['events'] = evr

# ---------------------------------------------------------------- figures
def fig_series(c, s, a, b, name, events):
    tt = T[s].loc[a:b]; spc = sp[c].loc[a:b]; idx = spc.index.to_timestamp()
    fig, axs = plt.subplots(3, 1, figsize=(10, 6.2), sharex=True)
    axs[0].plot(idx, spc.values, color='#1f4e8c'); axs[0].set_ylabel('écart, points de base')
    axs[1].bar(idx, sp[c].diff().abs().loc[a:b].values, width=20, color='#8a63a8'); axs[1].set_ylabel('|variation| mensuelle, pb')
    axs[2].plot(tt.index.to_timestamp(), tt.g.values * 100, color='#d6402a', marker='o', ms=2.5); axs[2].set_ylabel('colère, % des mots')
    for mo, lab in events:
        for ax in axs: ax.axvline(pd.Period(mo, 'M').to_timestamp(), color='k', ls='--', lw=.7)
        axs[0].text(pd.Period(mo, 'M').to_timestamp(), axs[0].get_ylim()[1], ' ' + lab, fontsize=7, va='top')
    axs[0].set_title(name, fontsize=10); fig.tight_layout(); return fig

fig_series('FR', 'senat', '1999-01', '2026-10', 'France : écart OAT-Bund 10 ans et colère au Sénat, 1999-2026', []).savefig(F / 'fr_long.png', dpi=120)
fig_series('IT', 'italia', '2006-01', '2022-12', 'Italie : écart BTP-Bund 10 ans et colère à la Camera, 2006-2022', []).savefig(F / 'it_long.png', dpi=120)
fig_series('FR', 'senat', '2023-01', '2026-10', 'France 2023-2026 : Sénat', EV['FR']).savefig(F / 'fr_events.png', dpi=120)
fig_series('IT', 'italia', '2010-01', '2019-12', 'Italie 2010-2019 : Camera', EV['IT']).savefig(F / 'it_events.png', dpi=120)
plt.close('all')

# lag profile: anger and volume anomaly vs volatility, with NW CI
fig, axs = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
for ax, s in zip(axs, ('assemblee', 'senat', 'fr_both', 'italia')):
    for k, col in (('g', '#d6402a'), ('logn', '#3a8c74'), ('a', '#aa782c')):
        d = C[(C.src == s) & (C.x == k) & (C.tf == 'anom') & (C.y == 'vol')].sort_values('lag')
        ax.errorbar(d.lag + {'g': -.15, 'logn': 0, 'a': .15}[k], d.r, yerr=[d.r - d.lo, d.hi - d.r], fmt='o', ms=3, color=col, label=XN[k], lw=1)
    ax.axhline(0, color='k', lw=.7); ax.set_title(NAME[s], fontsize=9); ax.set_xlabel('décalage (mois)')
axs[0].set_ylabel('corrélation avec |Δ écart|'); axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(F / 'lags_vol.png', dpi=120); plt.close(fig)

# scatter anomaly anger vs volatility anomaly
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, s in zip(axs, ('senat', 'italia')):
    c = CTRY[s]; d = pd.concat([X[(s, 'g', 'anom')] * 100, anomaly(Y[(c, 'vol')])], axis=1).dropna()
    ax.scatter(d.iloc[:, 0], d.iloc[:, 1], s=8, alpha=.5, color='#1f4e8c')
    ax.set_xlabel('colère, anomalie (points de %)'); ax.set_ylabel('|Δ écart|, anomalie (pb)'); ax.set_title(NAME[s], fontsize=9)
fig.tight_layout(); fig.savefig(F / 'scatter.png', dpi=120); plt.close(fig)

json.dump(R, open(S / 'results.json', 'w'), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(json.dumps({k: R[k] for k in ('fred_vs_ecb_max_abs_diff_bp', 'tension_coverage', 'grid', 'grid_by_y', 'power')}, indent=1, default=str))
print(PRIM[['src', 'x', 'lag', 'n', 'r', 'lo', 'hi', 'p', 'p_placebo']].to_string())
print(pd.DataFrame(R['top'])[['src', 'x', 'tf', 'y', 'lag', 'n', 'r', 'lo', 'hi', 'p', 'q_bh', 'p_placebo']].to_string())
print(E[E.y == 'vol'][['src', 'x', 'n', 'b_epu', 'p_epu', 'b_x', 'b_x_lo', 'b_x_hi', 'p_x', 'dr2', 'corr_x_epu']].to_string())
print(E[E.y == 'change'][['src', 'x', 'n', 'b_epu', 'p_epu', 'b_x', 'p_x', 'dr2']].to_string())
print(json.dumps(R['epu_alone'], indent=0)); print(pd.DataFrame(evr).to_string())

# ---------------------------------------------------------------- HTML report (self-contained)
import base64, html as H
def img(n): return f'<img alt="{n}" src="data:image/png;base64,{base64.b64encode((F / n).read_bytes()).decode()}">'
def f2(v, d=2): return '' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:.{d}f}'.replace('-', '−')
P = pd.DataFrame(R['primary'])
def prim_rows():
    out = []
    for s in ('assemblee', 'senat', 'fr_both', 'italia'):
        for k in ('g', 'v', 'a', 'logn'):
            d = P[(P.src == s) & (P.x == k) & (P.lag == 0)].iloc[0]; d1 = P[(P.src == s) & (P.x == k) & (P.lag == 1)].iloc[0]
            out.append(f"<tr><td>{NAME[s]}</td><td>{XN[k]}</td><td>{int(d.n)}</td><td>{f2(d.r)} [{f2(d.lo)} ; {f2(d.hi)}]</td>"
                       f"<td>{f2(d.p_placebo)}</td><td>{f2(d1.r)} [{f2(d1.lo)} ; {f2(d1.hi)}]</td><td>{f2(d1.p_placebo)}</td></tr>")
    return '\n'.join(out)
def epu_rows():
    out = []
    for d in R['epu']:
        if d['y'] != 'vol': continue
        out.append(f"<tr><td>{NAME[d['src']]}</td><td>{XN[d['x']]}</td><td>{d['n']}</td><td>{f2(d['b_epu'])} [{f2(d['b_epu_lo'])} ; {f2(d['b_epu_hi'])}]</td>"
                   f"<td>{f2(d['b_x'])} [{f2(d['b_x_lo'])} ; {f2(d['b_x_hi'])}]</td><td>{f2(d['p_x'], 3)}</td><td>{f2(d['dr2'], 3)}</td></tr>")
    return '\n'.join(out)
def ev_rows():
    return '\n'.join(f"<tr><td>{e['mois']}</td><td>{H.escape(e['evenement'])}</td><td>{NAME[e['source']]}</td><td>{f2(e['spread_bp'], 0)}</td><td>{f2(e['d_spread_bp'], 1)}</td>"
                     f"<td>{f2(e['vol_z'], 1)}</td><td>{f2(e['g_z'], 1) or 'non mesuré'}</td><td>{f2(e['logn_z'], 1)}</td><td>{e['rows']}</td></tr>" for e in R['events'])
G = R['grid']; PW = R['power']; EA = R['epu_alone']
page = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tension et écarts de taux</title><style>
:root{{--bg:#fbfaf7;--fg:#1c1c1c;--mute:#666;--line:#ddd;--acc:#1f4e8c}}
@media (prefers-color-scheme:dark){{:root{{--bg:#141414;--fg:#eee;--mute:#aaa;--line:#333;--acc:#8fb3ef}} img{{filter:invert(.92) hue-rotate(180deg)}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:980px;margin:0 auto;padding:24px 16px}}
h1{{font-size:22px;margin:0 0 8px}} h2{{font-size:17px;margin:32px 0 8px;border-top:1px solid var(--line);padding-top:16px}}
.ans{{font-size:17px;border-left:4px solid var(--acc);padding:8px 14px;margin:12px 0}} .m{{color:var(--mute);font-size:13px}}
table{{border-collapse:collapse;font-size:13px;margin:8px 0;width:100%;display:block;overflow-x:auto}} td,th{{border-bottom:1px solid var(--line);padding:4px 8px;text-align:left;white-space:nowrap}}
img{{max-width:100%;height:auto}} ul{{padding-left:20px}}</style></head><body>
<h1>La tension parlementaire et les écarts de taux souverains</h1>
<p class="m"><b>Règle.</b> Le signal de tension est calculé uniquement à partir des données de la compétition (train.parquet, italy.parquet). Les écarts de taux et l'indice d'incertitude de politique économique servent seulement de cible ou de repère de comparaison, jamais d'entrée du signal.</p>
<p class="ans"><b>Réponse.</b> Non : sur 1996-2026 selon les séries, la colère, la valence, l'activation et le volume des discours ne suivent ni le niveau, ni la variation, ni la volatilité de l'écart France-Allemagne ou Italie-Allemagne à 10 ans, au pas mensuel, et n'ajoutent rien à l'indice d'incertitude de politique économique.</p>
<p class="m">Écart = taux à 10 ans du pays moins taux allemand, en points de base (pb). Données mensuelles seulement. Test honnête : un résultat nul est un résultat.</p>

<h2>1. Ce qui tient</h2>
<ul>
<li>Test principal : colère du mois contre volatilité du mois (|variation| de l'écart). Corrélation proche de zéro partout. Sénat {f2(P[(P.src=='senat')&(P.x=='g')&(P.lag==0)].r.iloc[0])}, Assemblée {f2(P[(P.src=='assemblee')&(P.x=='g')&(P.lag==0)].r.iloc[0])}, Italie {f2(P[(P.src=='italia')&(P.x=='g')&(P.lag==0)].r.iloc[0])}.</li>
<li>Grille complète : {G['n_tests']} tests (4 séries, 4 mesures, 2 transformations, 4 cibles, décalages −3 à +3). {G['n_p05']} ont p &lt; 0,05. Le hasard seul en donne {str(G['expected_p05']).replace('.', ',')}. Après correction de Benjamini-Hochberg : {G['n_q10']} test à q &lt; 0,10.</li>
<li>L'indice d'incertitude de politique économique (Economic Policy Uncertainty, EPU), fondé sur la presse, suit un peu la volatilité (coefficient standardisé de 0,09 à 0,21, p entre 0,01 et 0,06 dans la régression). La tension ajoute au plus {f2(max(d['dr2'] for d in R['epu'] if d['y']=='vol'), 3)} de R² à l'EPU.</li>
<li>Événements : les grands chocs de marché ne sont pas des pics de colère. Dissolution de juin 2024 : volatilité à +5,6 écarts types, colère au Sénat à −2,2. Novembre 2011 en Italie : +121 pb, colère à −0,6.</li>
</ul>

<h2>2. Ce qui ne tient pas, ou pas assez</h2>
<ul>
<li>Italie : colère du mois contre niveau de l'écart du mois suivant, r = {f2(R['top'][0]['r'])} [{f2(R['top'][0]['lo'])} ; {f2(R['top'][0]['hi'])}], p = {f2(R['top'][0]['p'], 4)}. Signe négatif : plus de colère quand l'écart est bas. Il ne survit pas à la correction multiple (q = {f2(R['top'][0]['q_bh'])}). Les niveaux sont lissés, donc le placebo est trop permissif pour eux.</li>
<li>Italie : valence et volatilité, coefficient 0,13 [0,01 ; 0,26] avec l'EPU. Un seul test sur 16, signe contraire à l'intuition. À lire comme du bruit.</li>
<li>Activation à l'Assemblée, mois suivant : r = −0,16 [−0,31 ; −0,01]. Isolé, signe inverse de l'hypothèse.</li>
</ul>

<h2>3. Limites de puissance</h2>
<ul>
<li>Plus petite corrélation détectable (puissance 80 %, seuil 5 %) : Sénat {f2(PW['senat']['mde_r'])} ({PW['senat']['n']} mois), Assemblée {f2(PW['assemblee']['mde_r'])} ({PW['assemblee']['n']}), Italie {f2(PW['italia']['mde_r'])} ({PW['italia']['n']}). Un lien réel de 0,10 passerait inaperçu.</li>
<li>Pas de données quotidiennes gratuites et officielles pour la France et l'Italie sans clé d'interface de programmation (API). La Banque de France publie le taux de l'échéance constante à 10 ans (TEC 10) chaque jour, mais l'export ouvert est vide. La volatilité est donc une |variation| de moyennes mensuelles : elle lisse les chocs de quelques jours.</li>
<li>Le corpus est un échantillon (environ 70 % des lignes par chambre et par année). Les mois de moins de {MINROWS} discours sont retirés (vacances du Sénat, juillet à septembre).</li>
<li>Ruptures de transcription (Assemblée 2014, 2017, 2020, 2021 ; Italie 2018) : absorbées par les effets fixes d'année et de mois. Ces effets retirent aussi toute tendance commune lente. On teste donc seulement les écarts mois par mois.</li>
<li>Fenêtres : Assemblée 2007-2024, Sénat 1996-2026, Italie 2006-2022. La chute de Bayrou (septembre 2025) tombe pendant la vacance du Sénat : non mesurable.</li>
<li>La colère mesure le ton (fraction de mots négatifs à forte activation), pas la gravité politique. Une motion de censure peut se dire calmement.</li>
</ul>

<h2>Corrélations principales : tension contre volatilité</h2>
<p class="m">Mesures en anomalie (moyenne de l'année et du mois calendaire retirées). Intervalle de confiance (IC) à 95 % de Newey-West (3 décalages). Placebo : p sur 1 000 permutations des mois au sein de chaque année.</p>
<table><tr><th>Série</th><th>Mesure</th><th>Mois</th><th>r même mois [IC 95 %]</th><th>p placebo</th><th>r mois suivant [IC 95 %]</th><th>p placebo</th></tr>{prim_rows()}</table>
{img('lags_vol.png')}
<p class="m">Décalage positif : la tension du mois t est comparée au marché du mois t + k.</p>

<h2>Séries longues</h2>
{img('fr_long.png')}{img('it_long.png')}{img('scatter.png')}

<h2>Apport au-delà de l'EPU</h2>
<p class="m">Volatilité (anomalie) régressée sur EPU (anomalie, logarithme), tension et volatilité du mois précédent. Coefficients standardisés, Newey-West. ΔR² = gain de R² dû à la tension.</p>
<table><tr><th>Série</th><th>Mesure</th><th>Mois</th><th>EPU [IC 95 %]</th><th>Tension [IC 95 %]</th><th>p tension</th><th>ΔR²</th></tr>{epu_rows()}</table>
<p class="m">EPU seul contre la variation de l'écart, 1999-2026 : France r = {f2(EA['FR|change|1999-01..2026-10']['r'])} [{f2(EA['FR|change|1999-01..2026-10']['lo'])} ; {f2(EA['FR|change|1999-01..2026-10']['hi'])}], Italie r = {f2(EA['IT|change|1999-01..2026-10']['r'])} [{f2(EA['IT|change|1999-01..2026-10']['lo'])} ; {f2(EA['IT|change|1999-01..2026-10']['hi'])}]. Le repère lui-même est faible au pas mensuel.</p>

<h2>Fenêtres d'événements</h2>
<p class="m">z = écart du mois à la moyenne des 24 mois autour (hors mois voisins), en écarts types. Colère et volume : Sénat pour la France, Camera pour l'Italie.</p>
<table><tr><th>Mois</th><th>Événement</th><th>Série</th><th>Écart (pb)</th><th>Variation (pb)</th><th>z volatilité</th><th>z colère</th><th>z volume</th><th>Discours</th></tr>{ev_rows()}</table>
{img('fr_events.png')}{img('it_events.png')}

<h2>Sources et méthode</h2>
<ul>
<li>Taux : Banque centrale européenne (BCE), taux d'intérêt à long terme pour la convergence, jeu IRS, séries IRS.M.FR/DE/IT.L.L40.CI.0000.EUR.N.Z, moyennes mensuelles. Contrôle : Federal Reserve Economic Data (FRED) IRLTLT01FRM156N, IRLTLT01DEM156N, IRLTLT01ITM156N, écart maximal {f2(R['fred_vs_ecb_max_abs_diff_bp']['FR'], 1)} pb.</li>
<li>EPU : Baker, Bloom et Davis, fichier Europe_Policy_Uncertainty_Data.xlsx, colonnes France_News_Index et Italy_News_Index.</li>
<li>Discours retenus : plus de 5 mots, hors vidéo, hors présidence de séance et formules, au moins un mot du lexique NRC (National Research Council Canada). Colère = ctx_negative_high_arousal_fraction ; valence = nrc_V_mean ; activation = nrc_A_mean ; volume = logarithme du nombre de discours.</li>
<li>Détail : spreads.py, results.json, correlations.csv, data/SOURCES.md.</li>
</ul></body></html>"""
(S / 'spreads.html').write_text(page)
