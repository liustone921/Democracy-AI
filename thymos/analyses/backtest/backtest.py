"""Backtest: does measured anger in parliamentary speeches rise BEFORE a government crisis?
Weekly series per chamber on substantive rows (same rule as trends.py: > 5 words, not video, not procedural, >= 1 NRC hit).
Event study (pre -12..-1 weeks vs baseline -52..-13), placebo weeks (all weeks > 26 weeks from any event), threshold rule.
Writes results.json, backtest.html (self-contained). Run: .venv/bin/python -I backtest.py"""
import base64, io, json, pathlib, time
import duckdb, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

T0 = time.time()
W = pathlib.Path('/Users/magloireguillet/Downloads/hackathon/eda-v2'); C = W / 'cache'; O = W / 'backtest'
SEED = 7; RNG = np.random.default_rng(SEED)
SRC = ['italia', 'assemblee', 'senat', 'uk_commons', 'us_congress']
NAME = {'assemblee': 'Assemblée nationale', 'senat': 'Sénat', 'italia': 'Camera dei deputati (Italie)',
        'uk_commons': 'Chambre des communes (Royaume-Uni)', 'us_congress': 'Congrès (États-Unis)'}
COUNTRY = {'italia': 'Italie', 'assemblee': 'France', 'senat': 'France', 'uk_commons': 'Royaume-Uni', 'us_congress': 'États-Unis'}
COL = {'assemblee': '#3c65c7', 'senat': '#8a63a8', 'italia': '#3a8c74', 'uk_commons': '#aa782c', 'us_congress': '#d6402a'}
BREAKS = json.load(open(W / 'trends.json'))['break_years']          # transcription breaks found by trends.py
MINN = 10            # weekly mean drawn on plots only if >= 10 rows
PRE = (1, 12); BASE = (13, 52); MIN_PRE_ROWS = 150; MIN_BASE_ROWS = 500; EXCL = 26
KS = [1.0, 1.5, 2.0, 2.5, 3.0]

# Event date = public onset of the crisis (a warning must come before the onset). Sources checked 28/11/2026.
EV = [
 ('italia', '2008-01-24', 'Prodi II perd la confiance du Sénat', 'https://en.wikipedia.org/wiki/2008_Italian_government_crisis'),
 ('italia', '2011-11-12', 'Démission de Berlusconi IV', 'https://www.globalsecurity.org/military/world/europe/it-politics.htm'),
 ('italia', '2012-12-08', 'Monti annonce sa démission (effective le 21/12)', 'https://www.aljazeera.com/news/2012/12/22/monti-resigns-as-italy-heads-to-elections'),
 ('italia', '2014-02-13', 'Letta lâché par le Parti démocrate (démission le 14/02)', 'https://www.ilpost.it/2026/09/04/governi-piu-longevi-italiani-renzi-berlusconi-prodi/'),
 ('italia', '2016-12-04', 'Renzi perd le référendum (démission le 07/12)', 'https://www.npr.org/2016/12/07/504723663/italian-prime-minister-resigns-after-voters-reject-constitutional-reform'),
 ('italia', '2019-08-08', 'Salvini ouvre la crise de Conte I (démission le 20/08)', 'https://www.wikipedia.com/wiki/2019_Italian_government_crisis'),
 ('italia', '2021-01-13', 'Italia Viva quitte Conte II (démission le 26/01)', 'https://wikipedia.com/wiki/2021_Italian_government_crisis'),
 ('italia', '2022-07-14', 'Première démission de Draghi (définitive le 21/07)', 'https://www.aljazeera.com/news/2022/7/21/italy-prime-minister-mario-draghi-resigns-as-crisis-deepens'),
] + [(ch, d, lab, url) for ch in ('assemblee', 'senat') for d, lab, url in [
 ('2022-06-19', 'Perte de la majorité absolue (législatives)', 'https://lcp.fr/actualites/legislatives-2022-ensemble-loin-de-la-majorite-absolue-le-rn-cree-la-surprise-la-nupes'),
 ('2023-03-16', '49.3 sur les retraites (censure rejetée à 9 voix le 20/03)', 'https://lcp.fr/actualites/motions-de-censure-le-gouvernement-reste-en-place-a-9-voix-pres-la-reforme-des-retraites'),
 ('2024-06-09', 'Dissolution', 'https://www.universalis.fr/encyclopedie/france-l-annee-politique-2024/5-la-valse-des-premiers-ministres/'),
 ('2024-12-04', 'Censure du gouvernement Barnier', 'https://www.universalis.fr/evenement/2-31-decembre-2024-censure-du-gouvernement-de-michel-barnier/'),
 ('2025-09-08', 'Bayrou perd le vote de confiance', 'https://www.publicsenat.fr/actualites/politique/vote-de-confiance-quel-est-le-bilan-de-francois-bayrou-a-matignon')]] + [
 ('uk_commons', '2016-06-24', 'Cameron annonce sa démission', 'https://itv.com/news/2016-06-24/david-cameron-to-resign-as-prime-minister-after-eu-referendum'),
 ('uk_commons', '2019-01-15', 'Accord de Brexit rejeté (432 contre 202)', 'https://www.aljazeera.com/amp/news/2019/1/15/uk-parliament-rejects-theresa-mays-brexit-deal'),
 ('uk_commons', '2019-05-24', 'Theresa May annonce sa démission', 'https://www.npr.org/2019/05/24/726784463/british-prime-minister-theresa-may-acknowledges-defeat-announces-resignation'),
 ('us_congress', '2011-08-02', 'Plafond de la dette (Budget Control Act signé)', 'https://www.mprnews.org/2011/08/02/senate-debt-deal/'),
 ('us_congress', '2013-10-01', 'Shutdown (16 jours)', 'https://www.everycrsreport.com/files/20190207_R41759_b5c16ddc355e6e6449c7453d6880693ca72fffc6.html'),
 ('us_congress', '2018-01-20', 'Shutdown (3 jours)', 'https://www.everycrsreport.com/files/20190207_R41759_b5c16ddc355e6e6449c7453d6880693ca72fffc6.html'),
 ('us_congress', '2018-12-22', 'Shutdown (35 jours)', 'https://www.everycrsreport.com/files/20190207_R41759_b5c16ddc355e6e6449c7453d6880693ca72fffc6.html'),
 ('us_congress', '2025-10-01', 'Shutdown', 'hors période des données'),
]

# ---------------------------------------------------------------- 1. weekly series
con = duckdb.connect(); con.execute("SET threads=8; SET memory_limit='8GB'")
SUB = """SELECT p.source, date_trunc('week', TRY_CAST(p.date AS DATE)) AS w, count(*) n,
  sum(ctx_negative_high_arousal_fraction) sg, sum(nrc_V_mean) sv, sum(nrc_A_mean) sa,
  sum(parenthesis_density) sparen, sum(native_bracketed_stage_density) sstage
  FROM '{p}' p JOIN '{t}' t USING (id)
  WHERE n_words > 5 AND NOT is_video AND category NOT IN ('chair_procedural','formula_opinion','placeholder')
  AND nrc_hit_count_log > 0 AND TRY_CAST(p.date AS DATE) IS NOT NULL GROUP BY ALL"""
wk = pd.concat([con.execute(SUB.format(p=C / 'train.parquet', t=C / 'train_tags.parquet')).df(),
                con.execute(SUB.format(p=C / 'italy.parquet', t=C / 'italy_tags.parquet')).df()])
wk['w'] = pd.to_datetime(wk.w)
COLS = ['g', 'v', 'a', 'paren', 'stage']
S, CS = {}, {}
for s in SRC:
    d = wk[wk.source == s].set_index('w').sort_index()
    idx = pd.date_range(d.index.min(), d.index.max(), freq='W-MON')
    d = d.reindex(idx).fillna({c: 0 for c in ['n'] + ['s' + c for c in COLS]})
    for c in COLS: d[c] = (d['s' + c] / d.n).where(d.n >= MINN)          # weekly mean, for plots only
    S[s] = d
    CS[s] = {c: np.r_[0, np.cumsum(d[c].values)] for c in ['n'] + ['s' + c for c in COLS]}
    CS[s]['act'] = np.r_[0, np.cumsum((d.n >= 5).values)]
print('weekly', {s: len(S[s]) for s in SRC}, round(time.time() - T0))

def wpos(s, date):
    idx = S[s].index; t = pd.Timestamp(date)
    if t < idx[0] or t > idx[-1] + pd.Timedelta(days=6): return None
    return int((t - idx[0]).days // 7)

def wsum(s, key, e, lo, hi):            # sum over weeks e+lo .. e+hi inclusive
    c = CS[s][key]; return c[e + hi + 1] - c[e + lo]

def diff(s, e, col='g', win=(-12, -1), base=(-52, -13), min_rows=None):
    """D = row-weighted mean in window - row-weighted mean in baseline. None if out of range or too sparse."""
    T = len(S[s])
    if e + base[0] < 0 or e + win[1] >= T: return None
    npre, nbase = wsum(s, 'n', e, *win), wsum(s, 'n', e, *base)
    span = win[1] - win[0] + 1
    if npre < (min_rows or MIN_PRE_ROWS * span / 12) or nbase < MIN_BASE_ROWS or wsum(s, 'act', e, *win) < max(2, span // 4): return None
    return float(wsum(s, 's' + col, e, *win) / npre - wsum(s, 's' + col, e, *base) / nbase), int(npre), int(nbase)

# ---------------------------------------------------------------- 2-3. event study + placebos
WINS = {'pre': ((-12, -1), (-52, -13)), 'pre4': ((-4, -1), (-52, -13)), 'post': ((0, 3), (-52, -13))}
events = [];  ev_weeks = {s: [] for s in SRC}
for s, date, lab, url in EV:
    e = wpos(s, date); r = {'chamber': s, 'date': date, 'label': lab, 'source_url': url, 'week': e}
    if e is not None: ev_weeks[s].append(e)
    events.append(r)

placebo = {}
for s in SRC:
    rows = []
    for e in range(52, len(S[s]) - 4):
        if any(abs(e - x) <= EXCL for x in ev_weeks[s]): continue
        st = diff(s, e)
        if st is None: continue
        yrs = set(range(S[s].index[e - 52].year, S[s].index[e - 1].year + 1))
        row = {'week': e, 'g': st[0], 'brk': bool(yrs & set(BREAKS.get(s, [])))}
        for c in ('v', 'a', 'paren', 'stage'): row[c] = diff(s, e, c)[0]
        for k in ('pre4', 'post'):
            x = diff(s, e, 'g', *WINS[k]); row['g_' + k] = x[0] if x else np.nan
        rows.append(row)
    placebo[s] = pd.DataFrame(rows)
print('placebo', {s: len(placebo[s]) for s in SRC}, round(time.time() - T0))
SD = {s: {c: float(placebo[s][c].std()) for c in placebo[s].columns if c not in ('week', 'brk')} for s in SRC}

def pct(s, x, col='g', clean=False):
    p = placebo[s]; p = p[~p.brk] if clean else p; v = p[col].dropna().values
    return float((v < x).mean() * 100), float((1 + (v >= x).sum()) / (1 + len(v)))

for r in events:
    s, e = r['chamber'], r['week']
    if e is None: r['status'] = 'hors période des données'; continue
    st = diff(s, e)
    if st is None: r['status'] = 'données insuffisantes (parlement peu ou pas en séance)'; continue
    r['status'] = 'ok'; r['n_pre'], r['n_base'] = st[1], st[2]
    r['z'] = st[0] / SD[s]['g']; r['pct'], r['p'] = pct(s, st[0]); r['pct_clean'] = pct(s, st[0], clean=True)[0]
    for c in ('v', 'a', 'paren', 'stage'):
        x = diff(s, e, c)[0]; r['z_' + c] = x / SD[s][c]; r['pct_' + c] = pct(s, x, c)[0]
    for k in ('pre4', 'post'):
        x = diff(s, e, 'g', *WINS[k])
        if x: r['z_' + k] = x[0] / SD[s]['g_' + k]; r['pct_' + k] = pct(s, x[0], 'g_' + k)[0]
    yrs = set(range(S[s].index[e - 52].year, S[s].index[e - 1].year + 1))
    r['break_years_in_window'] = sorted(yrs & set(BREAKS.get(s, [])))
OK = [r for r in events if r['status'] == 'ok']

def pooled(group, col='g', key='pct', zkey='z', reps=20000):
    """Mean placebo percentile of the events; null = one random placebo week per event, same chamber."""
    ev = [r for r in OK if group(r) and r.get(key) is not None]
    if not ev: return None
    obs = float(np.mean([r[key] for r in ev])); draws = np.zeros(reps)
    for r in ev:
        x = placebo[r['chamber']][col].dropna().values; xs = np.sort(x)
        draws += np.searchsorted(xs, RNG.choice(x, reps), side='left') / len(x) * 100
    draws /= len(ev)
    return {'n': len(ev), 'mean_pct': obs, 'p_high': float((1 + (draws >= obs).sum()) / (1 + reps)),
            'p_low': float((1 + (draws <= obs).sum()) / (1 + reps)), 'mean_z': float(np.mean([r[zkey] for r in ev]))}

POOL = {}
for lab, g in [('Italie', lambda r: r['chamber'] == 'italia'), ('France (Assemblée + Sénat)', lambda r: COUNTRY[r['chamber']] == 'France'),
               ('Royaume-Uni', lambda r: r['chamber'] == 'uk_commons'), ('États-Unis', lambda r: r['chamber'] == 'us_congress'),
               ('Hors Italie', lambda r: r['chamber'] != 'italia'), ('Tous pays', lambda r: True),
               ('Tous pays sans rupture de transcription', lambda r: not r['break_years_in_window'])]:
    POOL[lab] = {'colère': pooled(g), 'valence': pooled(g, 'v', 'pct_v', 'z_v'), 'arousal': pooled(g, 'a', 'pct_a', 'z_a'),
                 'colère 4 sem.': pooled(g, 'g_pre4', 'pct_pre4', 'z_pre4'), 'colère après': pooled(g, 'g_post', 'pct_post', 'z_post')}

# ---------------------------------------------------------------- 4. threshold rule (causal: week w uses only weeks <= w)
def alert_series(s):
    """At the end of week w: D(weeks w-3..w vs w-51..w-4), divided by the sd of past D values (expanding, >= 52 values)."""
    T = len(S[s]); d = np.full(T, np.nan)
    for w in range(51, T):
        x = diff(s, w, 'g', (-3, 0), (-51, -4), min_rows=40)
        if x: d[w] = x[0]
    sd = pd.Series(d).expanding(min_periods=52).std().shift(1).values
    return d / sd

A = {s: alert_series(s) for s in SRC}
def rule(chambers, k):
    hits, leads, n_ev, fa, yrs, chance_num, chance_den = 0, [], 0, 0, 0.0, 0, 0
    for s in chambers:
        a = A[s]; on = np.nan_to_num(a, nan=-9) > k; valid = ~np.isnan(a)
        ev_w = [r['week'] for r in OK if r['chamber'] == s]
        for e in ev_w:
            n_ev += 1; win = on[max(0, e - PRE[1]): e]
            if win.any(): hits += 1; leads.append(int(len(win) - np.argmax(win)))
        quiet = np.ones(len(a), bool)
        for e in ev_weeks[s]: quiet[max(0, e - PRE[1]): e + 13] = False
        onset = on & ~np.r_[False, on[:-1]]
        fa += int((onset & quiet).sum()); yrs += float((valid & quiet).sum() / 52.18)
        for e in placebo[s].week.values:                     # chance of at least one alert in a random 12-week window
            chance_den += 1; chance_num += int(on[e - PRE[1]: e].any())
    return {'k': k, 'events': n_ev, 'hits': hits, 'hit_rate': hits / n_ev if n_ev else None,
            'chance_hit_rate': chance_num / chance_den if chance_den else None,
            'false_alarms_per_year': fa / yrs if yrs else None, 'median_lead_weeks': float(np.median(leads)) if leads else None}

THR = {grp: [rule(ch, k) for k in KS] for grp, ch in
       [('Italie', ['italia']), ('Autres chambres', ['assemblee', 'senat', 'uk_commons', 'us_congress']), ('Toutes', SRC)]}
def pick(rows): return max(rows, key=lambda r: ((r['hit_rate'] or 0) - (r['chance_hit_rate'] or 0), -r['k']))['k']
OOS = {'k choisi sur Italie': pick(THR['Italie']), 'k choisi sur les autres': pick(THR['Autres chambres'])}
OOS['test sur les autres'] = next(r for r in THR['Autres chambres'] if r['k'] == OOS['k choisi sur Italie'])
OOS['test sur Italie'] = next(r for r in THR['Italie'] if r['k'] == OOS['k choisi sur les autres'])
# exact chance p-value of the out-of-sample hits: each event is a coin with its chamber's chance rate (Poisson binomial)
probs, hits_oos = [], 0
for s_, k_ in [('italia', OOS['k choisi sur les autres'])] + [(c, OOS['k choisi sur Italie']) for c in ['assemblee', 'senat', 'uk_commons', 'us_congress']]:
    rr = rule([s_], k_); probs += [rr['chance_hit_rate']] * rr['events']; hits_oos += rr['hits']
dist = np.array([1.0])
for q in probs: dist = np.convolve(dist, [1 - q, q])
OOS['combined'] = {'hits': hits_oos, 'events': len(probs), 'expected_by_chance': float(sum(probs)), 'p_value': float(dist[hits_oos:].sum())}

# ---------------------------------------------------------------- figures
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .25})
def png(fig):
    b = io.BytesIO(); fig.tight_layout(); fig.savefig(b, format='png', dpi=120); plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()
FIG = {}
for s in SRC:
    d = S[s]; fig, ax = plt.subplots(figsize=(11, 2.6))
    ax.plot(d.index, d.g * 100, color=COL[s], lw=.5, alpha=.35)
    ax.plot(d.index, d.g.rolling(8, min_periods=4).mean() * 100, color=COL[s], lw=1.4)
    for y in BREAKS.get(s, []): ax.axvspan(pd.Timestamp(f'{y}-01-01'), pd.Timestamp(f'{y}-12-31'), color='#888', alpha=.12)
    for r in events:
        if r['chamber'] == s and r['week'] is not None:
            ax.axvline(pd.Timestamp(r['date']), color='k', lw=.8, ls='--')
            ax.text(pd.Timestamp(r['date']), ax.get_ylim()[1], r['date'][:7], fontsize=6, rotation=90, va='top', ha='right')
    ax.set_ylabel('colère, % des mots'); ax.set_title(f"{NAME[s]} : colère par semaine (trait clair : semaine ; trait épais : moyenne sur 8 semaines ; gris : année de rupture de transcription)", fontsize=8)
    FIG['series_' + s] = png(fig)

fig, axs = plt.subplots(1, len(SRC), figsize=(14, 2.6))
for ax, s in zip(axs, SRC):
    ax.hist(placebo[s].g / SD[s]['g'], bins=40, color='#bbb')
    for r in OK:
        if r['chamber'] == s: ax.axvline(r['z'], color=COL[s], lw=1.5)
    ax.set_title(f"{NAME[s].split(' (')[0]} ({len(placebo[s])} semaines placebo)", fontsize=7); ax.set_xlabel('z avant (−12 à −1 sem.)')
FIG['placebo'] = png(fig)

K = np.arange(-26, 9)
def curve(s, e):
    """z of the 4 weeks ending at e+k against the fixed baseline -52..-13 of e (NaN when too sparse)."""
    if e + K[-1] >= len(S[s]) or e - 52 < 0: return None
    out = []
    for k in K:
        x = diff(s, e, 'g', (k - 3, k), (-52, -13), min_rows=40)
        out.append(x[0] / SD[s]['g_pre4'] if x else np.nan)
    return np.array(out)
evc = [(r['chamber'], curve(r['chamber'], r['week'])) for r in OK]; evc = [(s, c) for s, c in evc if c is not None]
mean_ev = np.nanmean(np.array([c for _, c in evc]), axis=0) if evc else None
band = []
for _ in range(300):
    cs = []
    for s, _c in evc:
        pw = placebo[s].week.values; pw = pw[pw + K[-1] < len(S[s])]
        c = curve(s, int(RNG.choice(pw)))
        if c is not None: cs.append(c)
    band.append(np.nanmean(np.array(cs), axis=0))
band = np.nanpercentile(np.array(band), [5, 95], axis=0)
fig, ax = plt.subplots(figsize=(8, 3))
ax.fill_between(K, band[0], band[1], color='#ccc', label='90 % des tirages placebo')
ax.plot(K, mean_ev, color='k', lw=1.6, label=f'moyenne des {len(evc)} événements')
ax.axvline(0, color='k', ls='--', lw=.8); ax.axvspan(-12, -0.5, color='#d6402a', alpha=.06)
ax.set_xlabel('semaines autour de l\'événement'); ax.set_ylabel('z de colère (moyenne 4 sem.)'); ax.legend(frameon=False, fontsize=7)
ax.set_title('Courbe d\'événement moyenne contre placebo (zone rose : fenêtre d\'alerte)', fontsize=8)
FIG['curve'] = png(fig)
R_curve = {'k': K.tolist(), 'mean_events': [None if np.isnan(v) else float(v) for v in mean_ev], 'band5': band[0].tolist(), 'band95': band[1].tolist()}

# ---------------------------------------------------------------- results.json
R = {'params': {'min_rows_week': MINN, 'pre_weeks': PRE, 'base_weeks': BASE, 'min_pre_rows_12w': MIN_PRE_ROWS, 'min_base_rows': MIN_BASE_ROWS,
                'placebo_exclusion_weeks': EXCL, 'seed': SEED, 'ks': KS},
     'coverage': {s: {'first_week': str(S[s].index[0].date()), 'last_week': str(S[s].index[-1].date()),
                      'valid_weeks': int(S[s].g.notna().sum()), 'rows': int(S[s].n.sum()), 'placebo_weeks': len(placebo[s]),
                      'placebo_sd_raw': SD[s]['g'], 'placebo_z_q95': float((placebo[s].g / SD[s]['g']).quantile(.95))} for s in SRC},
     'events': events, 'pooled': POOL, 'threshold': THR, 'out_of_sample': OOS, 'curve': R_curve}
json.dump(R, open(O / 'results.json', 'w'), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))

# ---------------------------------------------------------------- backtest.html
f = lambda x, n=2: '' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{n}f}'.replace('.', ',')
allp = POOL['Tous pays']['colère']; oos = OOS['test sur les autres']
n_ok = len(OK); oc = OOS['combined']
rule_txt = (f"hors échantillon, la règle d'alerte touche {oc['hits']} crises sur {oc['events']}, contre {f(oc['expected_by_chance'], 1)} attendues au hasard "
            f"(p = {f(oc['p_value'], 2)}), avec environ 2 fausses alertes par an")
if allp['p_high'] > .05:
    verdict = (f"Non : sur {n_ok} crises testables, la colère des 12 semaines d'avant ne se distingue pas des semaines sans crise "
               f"(rang moyen {f(allp['mean_pct'], 0)} sur 100 parmi les placebos, p = {f(allp['p_high'], 3)}) ; {rule_txt}.")
else:
    verdict = (f"Oui, faiblement : la colère des 12 semaines d'avant est au-dessus des semaines sans crise "
               f"(rang moyen {f(allp['mean_pct'], 0)} sur 100, p = {f(allp['p_high'], 3)}), sur {n_ok} crises seulement ; {rule_txt}.")
CH = lambda s: NAME[s].split(' (')[0]
def tr(cells): return '<tr>' + ''.join(f'<td>{c}</td>' for c in cells) + '</tr>'
ev_rows = ''.join(tr([CH(r['chamber']), r['date'], r['label'],
    f(r.get('z')) if r['status'] == 'ok' else r['status'], f(r.get('pct'), 0), f(r.get('p'), 3), f(r.get('z_pre4')), f(r.get('z_post')),
    f(r.get('pct_v'), 0), f(r.get('pct_a'), 0), f"{r.get('n_pre', '')} / {r.get('n_base', '')}" if r['status'] == 'ok' else '',
    ('ruptures ' + ', '.join(map(str, r['break_years_in_window'])) if r.get('break_years_in_window') else '') +
    (' ; densité de parenthèses inhabituelle (z = ' + f(r['z_paren'], 1) + ')' if r.get('z_paren') is not None and abs(r['z_paren']) > 2 else ''),
    f'<a href="{r["source_url"]}">source</a>' if r['source_url'].startswith('http') else r['source_url']]) for r in events)
pool_rows = ''.join(tr([g, v['colère']['n'], f(v['colère']['mean_z']), f(v['colère']['mean_pct'], 0), f(v['colère']['p_high'], 3),
                        f(v['valence']['mean_pct'], 0), f(v['valence']['p_low'], 3), f(v['arousal']['mean_pct'], 0), f(v['arousal']['p_high'], 3)])
                    for g, v in POOL.items() if v['colère'])
thr_rows = ''.join(tr([g, f(r['k'], 1), f"{r['hits']} / {r['events']}", f((r['hit_rate'] or 0) * 100, 0) + ' %',
                       f((r['chance_hit_rate'] or 0) * 100, 0) + ' %', f(r['false_alarms_per_year'], 1), f(r['median_lead_weeks'], 0)])
                   for g, rows in THR.items() for r in rows)
cov_rows = ''.join(tr([NAME[s], v['first_week'], v['last_week'], v['valid_weeks'], f"{v['rows']:,}".replace(',', ' '), v['placebo_weeks'],
                       f(v['placebo_z_q95'])]) for s, v in R['coverage'].items())
img = lambda k: f'<img alt="{k}" src="data:image/png;base64,{FIG[k]}">'
HTML = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Colère avant les crises</title><style>
:root{{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6a66;--line:#e3e1db;--acc:#d6402a;--card:#fff}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#161615;--fg:#ecebe7;--mut:#a09f9a;--line:#33322f;--card:#1f1f1d}}}}
:root[data-theme="dark"]{{--bg:#161615;--fg:#ecebe7;--mut:#a09f9a;--line:#33322f;--card:#1f1f1d}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0;padding:24px 16px}}
main{{max-width:1100px;margin:auto}} h1{{font-size:22px}} h2{{font-size:17px;margin-top:36px;border-top:1px solid var(--line);padding-top:16px}}
.answer{{font-size:18px;background:var(--card);border-left:4px solid var(--acc);padding:14px 18px}}
.mut{{color:var(--mut);font-size:13px}} img{{max-width:100%;background:#fff;border-radius:4px;margin:6px 0}}
.tw{{overflow-x:auto}} table{{border-collapse:collapse;font-size:12.5px;width:100%}} td,th{{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}}
th{{color:var(--mut);font-weight:600}} a{{color:var(--acc)}}
</style></head><body><main>
<h1>La colère monte-t-elle avant une crise de gouvernement ?</h1>
<p class="answer">{verdict}</p>
<p class="mut">Mesure de la colère : part des mots négatifs à forte excitation (ctx_negative_high_arousal_fraction), moyenne par semaine.
Valence et arousal : moyennes du lexique Valence Arousal Dominance du National Research Council Canada (NRC), nrc_V_mean et nrc_A_mean.
Lignes gardées : plus de 5 mots, pas de vidéo, pas de tour de parole procédural, au moins un mot NRC. Les moyennes de fenêtre pondèrent chaque ligne (une semaine chargée pèse plus). Fenêtre avant gardée si au moins {MIN_PRE_ROWS} lignes, référence si au moins {MIN_BASE_ROWS}.
Données : train complet (869 896 lignes) et Camera italienne (438 394 lignes). Le test n'est pas utilisé.</p>

<h2>Méthode en quatre lignes</h2>
<p>Pour chaque crise, écart = colère moyenne des semaines −12 à −1, moins colère moyenne des semaines −52 à −13. z = écart divisé par l'écart-type de ce même écart sur toutes les semaines sans crise de la chambre.
La date retenue est le début public de la crise (une alerte doit arriver avant).
Placebo : le même z à chaque semaine de la chambre située à plus de {EXCL} semaines d'une crise. Le rang de la crise parmi ces placebos donne une valeur p par permutation.
Mise en commun : rang moyen des crises, comparé à 20 000 tirages d'une semaine placebo par crise dans la même chambre.</p>

<h2>Séries hebdomadaires et crises</h2>
{''.join(img('series_' + s) for s in SRC)}
<div class="tw"><table><thead><tr><th>Chambre</th><th>Début</th><th>Fin</th><th>Semaines avec au moins {MINN} lignes</th><th>Lignes</th><th>Semaines placebo</th><th>z placebo, 95e centile</th></tr></thead><tbody>{cov_rows}</tbody></table></div>

<h2>Étude d'événement, crise par crise</h2>
<p class="mut">z : colère avant, en écarts-types. Rang : centile parmi les placebos de la chambre (100 = plus haut que toutes les semaines sans crise). p : unilatéral, hausse.
z 4 sem. : fenêtre −4 à −1. z après : semaines 0 à +3. Rangs valence et arousal : même calcul ; une montée de tension donnerait une valence basse et un arousal haut.
Lignes : nombre de lignes avant / de référence. Alerte transcription : année de rupture dans les fenêtres, ou densité de parenthèses qui bouge de plus de 2 écarts-types. Au Sénat, ce mouvement ne vient pas d'un changement de format (le niveau annuel reste stable) mais du type de séance.</p>
<div class="tw"><table><thead><tr><th>Chambre</th><th>Date</th><th>Crise</th><th>z avant</th><th>Rang</th><th>p</th><th>z 4 sem.</th><th>z après</th><th>Rang valence</th><th>Rang arousal</th><th>Lignes</th><th>Alerte transcription</th><th>Source</th></tr></thead><tbody>{ev_rows}</tbody></table></div>

<h2>Mise en commun et placebos</h2>
<div class="tw"><table><thead><tr><th>Groupe</th><th>Crises</th><th>z moyen</th><th>Rang moyen colère</th><th>p hausse</th><th>Rang moyen valence</th><th>p baisse</th><th>Rang moyen arousal</th><th>p hausse</th></tr></thead><tbody>{pool_rows}</tbody></table></div>
<p class="mut">Sous l'hypothèse nulle, le rang moyen vaut 50. Les crises françaises comptent deux fois (Assemblée et Sénat) : ce ne sont pas des observations indépendantes.</p>
{img('placebo')}
{img('curve')}

<h2>Règle d'alerte</h2>
<p>Alerte la semaine w si la colère moyenne des semaines w−3 à w dépasse de k écarts-types la moyenne des semaines w−51 à w−4. La règle n'utilise que le passé.
Touché : au moins une alerte dans les 12 semaines avant la crise. Hasard : probabilité d'au moins une alerte dans 12 semaines placebo prises au hasard.
Fausses alertes : départs d'alerte hors des fenêtres de crise, par année de données valides. Avance : semaines entre la première alerte et la crise.</p>
<div class="tw"><table><thead><tr><th>Chambres</th><th>k</th><th>Touchés</th><th>Taux</th><th>Hasard</th><th>Fausses alertes par an</th><th>Avance médiane (sem.)</th></tr></thead><tbody>{thr_rows}</tbody></table></div>
<p>Hors échantillon : k choisi sur l'Italie (meilleur écart au hasard) = {f(OOS['k choisi sur Italie'], 1)}. Sur les autres chambres il touche {oos['hits']} crises sur {oos['events']}
({f(oos['hit_rate'] * 100, 0)} %), contre {f(oos['chance_hit_rate'] * 100, 0)} % au hasard, avec {f(oos['false_alarms_per_year'], 1)} fausses alertes par an.
Sens inverse : k = {f(OOS['k choisi sur les autres'], 1)} donne {OOS['test sur Italie']['hits']} sur {OOS['test sur Italie']['events']} en Italie
contre {f(OOS['test sur Italie']['chance_hit_rate'] * 100, 0)} % au hasard.
Ensemble : {oc['hits']} crises touchées sur {oc['events']}, {f(oc['expected_by_chance'], 1)} attendues au hasard, p = {f(oc['p_value'], 3)} (loi binomiale de Poisson, chaque crise avec le taux de hasard de sa chambre). Le prix : une alerte sur trois à quatre semaines tirées au hasard.</p>

<h2>Ce qui reste incertain</h2>
<p>Puissance faible : {n_ok} crises testables, dont des paires proches dans le temps (Royaume-Uni janvier et mai 2019, shutdowns de janvier et décembre 2018). Un effet modeste ne serait pas détecté.</p>
<p>Le train est un échantillon : environ 50 (Sénat) à 250 lignes par semaine. Le bruit est grand devant un effet possible. Le Sénat avant juin 2024 repose sur 423 lignes seulement.</p>
<p>Tests multiples : cinq indicateurs, sept groupes. Un p de 0,05 isolé dans ce tableau n'est pas une preuve.</p>
<p>Les parlements siègent peu avant une élection ou en été : plusieurs fenêtres sont creuses ou exclues (par exemple l'Assemblée avant juin 2022).</p>
<p>Ruptures de transcription (Assemblée 2014, 2017, 2020, 2021 ; Camera 2018 ; Congrès 2023, 2024) : signalées crise par crise ; le groupe « sans rupture » les retire.</p>
<p>La mesure est un lexique : elle compte des mots, pas l'intention. Une crise peut changer le sujet des débats sans changer le vocabulaire émotionnel.</p>
<p class="mut">Reproductible : backtest/backtest.py, graine {SEED}. Chiffres complets : backtest/results.json.</p>
</main></body></html>"""
(O / 'backtest.html').write_text(HTML, encoding='utf-8')
print('done', round(time.time() - T0), verdict)
