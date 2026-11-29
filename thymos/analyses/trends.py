"""The two questions: (1) is the rise of political anger only American? (2) what causes it?
Designs: trends with controls, Assemblée vs Sénat difference-in-differences, theme composition vs within-theme
decomposition, monthly event studies, transcription-break flags. Writes trends.json + fig/t*.png.
Rows used: substantive analysis rows = not <= 5 words, not video, not procedural (team detector), at least one NRC hit.
Run after eda_v2.py (same EDA_TRAIN)."""
import json, os, pathlib, time
import duckdb, numpy as np, pandas as pd
import statsmodels.formula.api as smf
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

T0 = time.time()
W = pathlib.Path('/Users/magloireguillet/Downloads/hackathon/eda-v2'); CACHE = W / 'cache'; F = W / 'fig'
TRAIN = os.environ.get('EDA_TRAIN', 'cache/train.parquet'); TAGS = TRAIN.replace('.parquet', '_tags.parquet')
SRC = ['assemblee', 'senat', 'italia', 'uk_commons', 'us_congress']
COL = {'assemblee': '#3c65c7', 'senat': '#8a63a8', 'italia': '#3a8c74', 'uk_commons': '#aa782c', 'us_congress': '#d6402a'}
NAME = {'assemblee': 'Assemblée', 'senat': 'Sénat', 'italia': 'Camera (Italie)', 'uk_commons': 'Commons', 'us_congress': 'Congress'}
Y = {'g': 'colère', 'v': 'valence', 'a': 'arousal'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .25})
con = duckdb.connect(); con.execute("SET threads=8; SET memory_limit='9GB'")
LB = """CASE WHEN n_words<=3 THEN '1-3' WHEN n_words<=10 THEN '4-10' WHEN n_words<=30 THEN '11-30'
        WHEN n_words<=100 THEN '31-100' ELSE '100+' END"""
SEL = f"""SELECT p.source, p.year, TRY_CAST(substr(p.date,6,2) AS INT) AS mo, {LB} AS lenbin, t.theme, t.category, p.n_words,
    p.is_video, p.nrc_hit_count_log = 0 AS nohit, p.nrc_V_mean AS v, p.nrc_A_mean AS a, p.ctx_negative_high_arousal_fraction AS g,
    p.native_applause_cue AS applause, p.parenthesis_density AS paren, p.native_bracketed_stage_density AS stage"""
con.execute(f"""CREATE TABLE allrows AS {SEL} FROM '{W / TRAIN}' p JOIN '{W / TAGS}' t USING (id)
    UNION ALL {SEL} FROM '{CACHE / 'italy.parquet'}' p JOIN '{CACHE / 'italy_tags.parquet'}' t USING (id)""")
con.execute("""CREATE TABLE sub AS SELECT *, year + (CASE WHEN mo BETWEEN 1 AND 12 THEN (mo - .5) / 12 ELSE .5 END) AS t,
    CASE WHEN mo BETWEEN 1 AND 12 THEN year * 12 + mo - 1 END AS ym FROM allrows
    WHERE n_words > 5 AND NOT is_video AND category NOT IN ('chair_procedural','formula_opinion','placeholder') AND NOT nohit
    AND year IS NOT NULL""")
R = {'n_sub': con.execute("SELECT source, count(*), min(year), max(year) FROM sub GROUP BY 1 ORDER BY 1").fetchall()}

def fit(df, f):
    return smf.ols(f, df).fit(cov_type='HC1')

# ---------------------------------------------------------------- 1. trends per chamber, with controls
print('trends', time.time() - T0)
tr = {}
for s in SRC:
    for win, where in [('2008-2019', 'year BETWEEN 2008 AND 2019'), ('toute la période', 'TRUE')]:
        d = con.execute(f"SELECT * FROM sub WHERE source='{s}' AND {where}").df()
        if len(d) < 500 or d.year.nunique() < 4: continue
        out = {'n': len(d), 'span': [int(d.year.min()), int(d.year.max())]}
        for y in 'gva':
            m = fit(d, f'{y} ~ t + C(lenbin) + C(theme)')
            out[y] = (float(m.params['t'] * 10), float(m.bse['t'] * 10 * 1.96), float(d[y].mean()))
        tr[f'{s}|{win}'] = out
R['trends'] = tr  # slope per decade, CI half-width, mean level

# ---------------------------------------------------------------- 5. transcription breaks (done before the rest to flag them)
print('breaks', time.time() - T0)
yb = con.execute("""SELECT source, year, count(*) n, avg(applause) applause, avg(paren) paren, avg(stage) stage,
    avg((n_words<=5)::INT) short, avg((category IN ('chair_procedural','formula_opinion'))::INT) proc, median(n_words) medw, avg(nohit::INT) nohit
    FROM allrows WHERE year IS NOT NULL GROUP BY ALL HAVING count(*) >= 200 ORDER BY ALL""").df()
flags = []
for s, d in yb.groupby('source'):
    for c in ('applause', 'paren', 'stage', 'short', 'proc', 'medw'):
        x = d.set_index('year')[c]; r = x / x.shift(1)
        for yr, ratio in r.items():
            prev = x.shift(1)[yr]
            if pd.notna(ratio) and (ratio > 2.5 or ratio < 0.4) and max(prev, x[yr]) > (0.002 if c != 'medw' else 1):
                flags.append({'source': s, 'year': int(yr), 'marker': c, 'before': round(float(prev), 4), 'after': round(float(x[yr]), 4)})
R['breaks'] = flags
R['break_years'] = {s: sorted({f['year'] for f in flags if f['source'] == s}) for s in SRC}

# ---------------------------------------------------------------- 2. Assemblée vs Sénat difference-in-differences
print('did', time.time() - T0)
did = {}
CUTS = {'juin 2022 (Assemblée sans majorité)': 2022.46, 'juin 2017 (nouvelle législature)': 2017.46,
        'juin 2012 (nouvelle législature)': 2012.46, 'mars 2020 (Covid)': 2020.17}
for lab, c in CUTS.items():
    d = con.execute(f"""SELECT *, (source='assemblee')::INT AS treat, (t >= {c})::INT AS post FROM sub
        WHERE source IN ('assemblee','senat') AND t BETWEEN {c - 2.5} AND {c + 2}""").df()
    if d.post.nunique() < 2: continue
    out = {'n': len(d), 'n_by': d.groupby(['source', 'post']).size().to_dict()}
    for y in 'gva':
        m = fit(d, f'{y} ~ treat * post + C(lenbin) + C(theme)')
        k = 'treat:post'
        out[y] = (float(m.params[k]), float(m.bse[k] * 1.96))
        cell = d.groupby(['source', 'post'])[y].mean()
        out[y + '_cells'] = {f'{s}|{p}': round(float(v), 5) for (s, p), v in cell.items()}
    did[lab] = out
R['did'] = {k: {kk: (vv if kk != 'n_by' else {f'{a}|{b}': int(n) for (a, b), n in vv.items()}) for kk, vv in v.items()} for k, v in did.items()}

# ---------------------------------------------------------------- 3. composition (theme mix) vs within-theme
print('decomp', time.time() - T0)
dec = {}
def periods(s):
    if s == 'assemblee': return [('2017-2021', 2017, 2021, '2022-2024', 2022, 2024), ('2008-2013', 2008, 2013, '2014-2019', 2014, 2019)]
    return [('2008-2013', 2008, 2013, '2014-2019', 2014, 2019)]
for s in SRC:
    for la, a0, a1, lb, b0, b1 in periods(s):
        d = con.execute(f"""SELECT theme, (year BETWEEN {b0} AND {b1})::INT AS late, count(*) n, avg(g) g FROM sub
            WHERE source='{s}' AND (year BETWEEN {a0} AND {a1} OR year BETWEEN {b0} AND {b1}) GROUP BY ALL""").df()
        p = d.pivot(index='theme', columns='late', values=['n', 'g']).fillna(0)
        if p.shape[1] < 4 or p['n'][0].sum() < 300 or p['n'][1].sum() < 300: continue
        sA = p['n'][0] / p['n'][0].sum(); sB = p['n'][1] / p['n'][1].sum(); gA = p['g'][0]; gB = p['g'][1]
        tot = float((sB * gB).sum() - (sA * gA).sum())
        comp = float(((sB - sA) * (gA + gB) / 2).sum()); within = float(((gB - gA) * (sA + sB) / 2).sum())
        dec[f'{s}|{la} → {lb}'] = {'delta': tot, 'composition': comp, 'within': within, 'nA': int(p['n'][0].sum()), 'nB': int(p['n'][1].sum()),
                                   'gA': float((sA * gA).sum())}
R['decomp'] = dec

# ---------------------------------------------------------------- 4. monthly event studies
print('events', time.time() - T0)
EV = {'11 septembre (sept. 2001)': (2001, 9), 'crise financière (sept. 2008)': (2008, 9), 'vote du Brexit (juin 2016)': (2016, 6),
      'Covid (mars 2020)': (2020, 3), 'loi immigration (déc. 2023)': (2023, 12)}
ev = {}; curves = {}
for lab, (yy, mm) in EV.items():
    e = yy * 12 + mm - 1
    for s in SRC:
        d = con.execute(f"SELECT ym - {e} AS k, g FROM sub WHERE source='{s}' AND ym BETWEEN {e - 12} AND {e + 12}").df()
        if len(d) < 300 or (d.k < 0).sum() < 100 or (d.k >= 0).sum() < 100: continue
        b, a = d[d.k < 0].g, d[d.k >= 0].g
        diff = a.mean() - b.mean(); se = np.sqrt(a.var() / len(a) + b.var() / len(b))
        ev[f'{lab}|{s}'] = {'before': float(b.mean()), 'after': float(a.mean()), 'diff': float(diff), 'ci': float(1.96 * se),
                            'ratio': float(a.mean() / b.mean()), 'nb': int(len(b)), 'na': int(len(a))}
        curves[f'{lab}|{s}'] = d.groupby('k').g.mean()
R['events'] = ev

# ---------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 3, figsize=(12, 3.3))
for ax, y in zip(axs, 'gva'):
    rows = [(s, w) for s in SRC for w in ('2008-2019', 'toute la période') if f'{s}|{w}' in tr]
    for i, (s, w) in enumerate(rows):
        v, ci, _ = tr[f'{s}|{w}'][y]
        ax.errorbar(v, i, xerr=ci, fmt='o' if w == '2008-2019' else 's', color=COL[s], ms=4, mfc=COL[s] if w == '2008-2019' else 'white')
    ax.set_yticks(range(len(rows)), [f"{NAME[s]} {w}" for s, w in rows], fontsize=7); ax.axvline(0, color='k', lw=.8)
    ax.set_title(f'pente de {Y[y]} par décennie (IC 95 %)', fontsize=9)
fig.tight_layout(); fig.savefig(F / 't1_trends.png', dpi=130); plt.close(fig)

fig, axs = plt.subplots(1, len(EV), figsize=(14, 2.8), sharey=False)
for ax, lab in zip(axs, EV):
    for s in SRC:
        k = f'{lab}|{s}'
        if k in curves:
            c = curves[k]; ax.plot(c.index, c.values * 100, color=COL[s], lw=1.3, label=NAME[s])
    ax.axvline(-.5, color='k', lw=.8, ls='--'); ax.set_title(lab, fontsize=8); ax.set_xlabel('mois')
axs[0].set_ylabel('colère, % des mots'); axs[3].legend(frameon=False, fontsize=6)
fig.tight_layout(); fig.savefig(F / 't4_events.png', dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 3))
d = con.execute("""SELECT source, year, avg(g) g, count(*) n FROM sub WHERE source IN ('assemblee','senat') AND year>=2008
    GROUP BY ALL HAVING count(*)>=200 ORDER BY ALL""").df()
for s, x in d.groupby('source'):
    ax.plot(x.year, x.g * 100, color=COL[s], marker='o', ms=3, label=NAME[s])
ax.axvline(2022.46, color='k', ls='--', lw=.8); ax.text(2022.5, ax.get_ylim()[1] * .95, 'juin 2022', fontsize=7)
for yb_ in R['break_years'].get('assemblee', []):
    ax.axvspan(yb_ - .5, yb_ + .5, color='#999', alpha=.12)
ax.set_ylabel('colère, % des mots'); ax.legend(frameon=False); ax.set_title('Assemblée contre Sénat, lignes de fond (gris : année de rupture de transcription Assemblée)')
fig.tight_layout(); fig.savefig(F / 't2_did.png', dpi=130); plt.close(fig)

json.dump(R, open(W / 'trends.json', 'w'), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print('done', time.time() - T0)
