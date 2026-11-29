"""Backtest: did measured tension (anger, valence, arousal) and attention in a bill's debates say anything about its fate?
Rows: substantive rows as in trends.py (> 5 words, not video, not procedural, >= 1 NRC hit).
Match: rows of the chamber on the bill's sitting days (bills.csv) whose text hits the bill's keywords.
A day of a reading window counts as a debate day only if >= 3 keyword hits and >= 10 % of the day's substantive rows hit.
Shock = bill mean minus the chamber's trailing 365-day mean, the baseline reweighted to the bill's length mix,
in units of the baseline row SD. Topic shock = same, baseline restricted to keyword-hit rows of the trailing year.
Writes results.json, sort_textes.html (self-contained). Run: .venv/bin/python -I sort_textes.py"""
import base64, io, json, pathlib, time, textwrap
import duckdb, numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

T0 = time.time()
W = pathlib.Path('/Users/magloireguillet/Downloads/hackathon/eda-v2'); C = W / 'cache'; O = W / 'sort-textes'
SEED = 7; RNG = np.random.default_rng(SEED); NPERM = 20000
CH = {'AN': 'assemblee', 'SE': 'senat', 'US': 'us_congress'}
CHN = {'AN': 'Assemblée nationale', 'SE': 'Sénat', 'US': 'Congrès (États-Unis)'}
FLAGS = ['f_493', 'f_rejet', 'f_withdrawn', 'f_cmp_fail', 'f_cc_heavy', 'f_censure_motion']
FLN = {'f_493': 'article 49.3 utilisé', 'f_rejet': 'rejet en première lecture ou du texte de CMP', 'f_withdrawn': 'retiré ou abandonné',
       'f_cmp_fail': 'commission mixte paritaire (CMP) échouée', 'f_cc_heavy': 'forte censure du Conseil constitutionnel (10 articles ou plus, ou disposition centrale)',
       'f_censure_motion': 'motion de censure déposée', 'quiet': 'adopté sans incident'}
# date of the first 49.3 (to cut first-reading windows before the event, analysis 3). Sources: bills.csv dossiers.
EV493 = {'travail2016': '2016-05-10', 'macron2015': '2015-02-17', 'retraites2020': '2020-02-29', 'retraites2023': '2023-03-16',
         'plf2023': '2022-10-19', 'plf2024': '2023-10-18', 'plfss2024': '2023-10-25', 'plfss2025': '2024-12-02'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .25})
con = duckdb.connect(); con.execute("SET threads=8; SET memory_limit='9GB'")
LB = """CASE WHEN n_words<=10 THEN '6-10' WHEN n_words<=30 THEN '11-30' WHEN n_words<=100 THEN '31-100'
        WHEN n_words<=300 THEN '101-300' ELSE '300+' END"""
con.execute(f"""CREATE TABLE sub AS SELECT p.id, p.source, CAST(p.date AS DATE) AS d, {LB} AS lb, p.n_words,
    p.ctx_negative_high_arousal_fraction AS g, p.nrc_V_mean AS v, p.nrc_A_mean AS a, lower(p.clean_text) AS lt, p.clean_text AS txt
    FROM '{C / 'train.parquet'}' p JOIN '{C / 'train_tags.parquet'}' t USING (id)
    WHERE p.source IN ('assemblee','senat','us_congress') AND p.n_words > 5 AND NOT p.is_video
    AND t.category NOT IN ('chair_procedural','formula_opinion','placeholder') AND p.nrc_hit_count_log > 0
    AND TRY_CAST(p.date AS DATE) IS NOT NULL""")
daily = con.execute("""SELECT source, d, lb, count(*) n, sum(g) sg, sum(v) sv, sum(a) sa, sum(g*g) gg, sum(v*v) vv, sum(a*a) aa
    FROM sub GROUP BY ALL""").df()
daily['d'] = pd.to_datetime(daily.d)
dayn = daily.groupby(['source', 'd']).n.sum()
print('loaded', time.time() - T0)

B = pd.read_csv(O / 'bills.csv')
B[FLAGS + ['f_cc_any']] = B[FLAGS + ['f_cc_any']].fillna(0).astype(int)

def kwpat(kws):
    alt = '|'.join(k.strip().lower().replace("'", '.') for k in kws.split('|') if k.strip())
    return f"(?:^|[^\\pL])(?:{alt})".replace("'", "''")

def baseline(src, start, lbmix, days=365, topic_pat=None):
    """length-reweighted trailing mean and row SD of g, v, a; and the topic version when topic_pat is given"""
    lo, hi = start - pd.Timedelta(days=days), start - pd.Timedelta(days=1)
    if topic_pat is None:
        x = daily[(daily.source == src) & (daily.d >= lo) & (daily.d <= hi)].groupby('lb')[['n', 'sg', 'sv', 'sa', 'gg', 'vv', 'aa']].sum()
    else:
        x = con.execute(f"""SELECT lb, count(*) n, sum(g) sg, sum(v) sv, sum(a) sa, sum(g*g) gg, sum(v*v) vv, sum(a*a) aa FROM sub
            WHERE source='{src}' AND d BETWEEN '{lo.date()}' AND '{hi.date()}' AND regexp_matches(lt, '{topic_pat}') GROUP BY lb""").df().set_index('lb')
    if x.n.sum() < 50: return None
    w = lbmix.reindex(x.index).fillna(0); w = w / w.sum() if w.sum() > 0 else x.n / x.n.sum()
    out = {'n': int(x.n.sum())}
    for y in 'gva':
        m = x['s' + y] / x.n
        out[y] = float((w * m).sum())
        tot_m = x['s' + y].sum() / x.n.sum(); out[y + '_sd'] = float(np.sqrt(x[y + y].sum() / x.n.sum() - tot_m ** 2))
    return out

def boot_ci(vals, n=2000):
    if len(vals) < 5: return (np.nan, np.nan)
    idx = RNG.integers(0, len(vals), (n, len(vals)))
    m = vals[idx].mean(1); return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))

# ---------------------------------------------------------------- 1. per bill, per reading segment
rows, samples, daylog, matched = [], {}, [], []
for _, b in B.iterrows():
    pat = kwpat(b.keywords)
    for k, seg in enumerate(b.readings.split('|')):
        ch, s0, s1 = seg.split(':'); src = CH[ch]
        s0, s1 = pd.Timestamp(s0), pd.Timestamp(s1)
        cut = EV493.get(b.id) if k == 0 else None
        w0, w1 = s0 - pd.Timedelta(days=1), s1 + pd.Timedelta(days=1)
        dd = con.execute(f"""SELECT d, count(*) n, sum(regexp_matches(lt, '{pat}')::INT) h FROM sub
            WHERE source='{src}' AND d BETWEEN '{w0.date()}' AND '{w1.date()}' GROUP BY d ORDER BY d""").df()
        dd['keep'] = (dd.h >= 3) & (dd.h / dd.n >= .10)
        debate = [str(x)[:10] for x in dd[dd.keep].d]
        daylog.append({'id': b.id, 'seg': k, 'ch': ch, 'days_window': int((w1 - w0).days + 1), 'days_with_rows': int(len(dd)),
                       'debate_days': debate})
        if not debate:
            rows.append({'id': b.id, 'seg': k, 'ch': ch, 'start': str(s0.date()), 'n': 0}); continue
        dl = ','.join(f"DATE '{x}'" for x in debate)
        m = con.execute(f"""SELECT id, d, lb, g, v, a, n_words, txt FROM sub WHERE source='{src}' AND d IN ({dl})
            AND regexp_matches(lt, '{pat}')""").df()
        allday = int(dd[dd.keep].n.sum())
        r = {'id': b.id, 'seg': k, 'ch': ch, 'start': str(s0.date()), 'n': len(m), 'n_days': len(debate), 'n_day_rows': allday,
             'share': len(m) / allday, 'per_day': len(m) / len(debate), 'med_words': float(m.n_words.median())}
        # attention vs the chamber's ordinary daily volume (sample rows per sitting day, trailing year)
        tr = dayn.loc[src]; tr = tr[(tr.index >= s0 - pd.Timedelta(days=365)) & (tr.index < s0)]
        r['day_volume_ratio'] = float(dd[dd.keep].n.mean() / tr.mean()) if len(tr) else np.nan
        mix = m.lb.value_counts(normalize=True)
        bl = baseline(src, s0, mix); bt = baseline(src, s0, mix, topic_pat=pat)
        for y in 'gva':
            r[y] = float(m[y].mean()); r[y + '_ci'] = boot_ci(m[y].to_numpy())
            if bl: r[y + '_base'] = bl[y]; r[y + '_shock'] = (r[y] - bl[y]) / bl[y + '_sd']
            if bt: r[y + '_tshock'] = (r[y] - bt[y]) / bt[y + '_sd']
        md = con.execute(f"SELECT lb, g FROM sub WHERE source='{src}' AND d IN ({dl})").df()
        bd = baseline(src, s0, md.lb.value_counts(normalize=True))
        if bd: r['g_dshock'] = (md.g.mean() - bd['g']) / bd['g_sd']
        r['base_n'] = bl['n'] if bl else 0; r['tbase_n'] = bt['n'] if bt else 0
        if cut:
            mm = m[pd.to_datetime(m.d) < pd.Timestamp(cut)]
            if len(mm) >= 10 and bl:
                r['g_shock_pre493'] = (mm.g.mean() - bl['g']) / bl['g_sd']; r['n_pre493'] = len(mm)
        rows.append(r); matched.extend((b.id, ch, k, i) for i in m.id)
        samples.setdefault(b.id, []).extend(m.sample(min(len(m), 10 if k == 0 else 3), random_state=SEED).txt.str[:220].tolist())
S = pd.DataFrame(rows)
print('segments', time.time() - T0)

# per bill and chamber: pooled over segments (weighted by n)
def pool(g):
    w = g.n
    out = {'n': int(w.sum()), 'n_days': int(g.n_days.sum()), 'n_seg': len(g), 'share': float(g.n.sum() / g.n_day_rows.sum()),
           'per_day': float(g.n.sum() / g.n_days.sum()), 'day_volume_ratio': float(np.average(g.day_volume_ratio.fillna(1), weights=g.n_days))}
    for c in ['g', 'v', 'a', 'g_dshock', 'g_shock', 'v_shock', 'a_shock', 'g_tshock', 'v_tshock', 'a_tshock']:
        ok = g[c].notna() if c in g else pd.Series(False, index=g.index)
        out[c] = float(np.average(g.loc[ok, c], weights=w[ok])) if ok.any() else np.nan
    return out
P = pd.DataFrame([dict(id=i, ch=c, **pool(g)) for (i, c), g in S[S.n > 0].groupby(['id', 'ch'])])
P = P.merge(B[['id', 'country', 'title', 'end_date', 'end_kind', 'f_cc_any'] + FLAGS], on='id')
P['quiet'] = (P[FLAGS].sum(1) == 0).astype(int)
first_start = S.groupby('id').start.min()
P['shuttle_days'] = [(pd.Timestamp(e) - pd.Timestamp(first_start[i])).days if isinstance(e, str) and e else np.nan
                     for i, e in zip(P.id, P.end_date)]

# ---------------------------------------------------------------- 1b. group-level tension (in-data group labels, partis/rows_labelled.parquet)
con.register('mt', pd.DataFrame(matched, columns=['bill', 'ch', 'seg', 'id']))
GL = con.execute(f"""SELECT mt.bill, mt.ch, mt.seg, l.side, l.grp, s.g FROM mt JOIN '{W / 'partis' / 'rows_labelled.parquet'}' l USING (id)
    JOIN sub s USING (id) WHERE l.side IS NOT NULL""").df()
grp_bill = GL.groupby(['bill', 'ch', 'side']).g.agg(['mean', 'size']).unstack('side')
grp_bill.columns = [f'{a}_{b}' for a, b in grp_bill.columns]; grp_bill = grp_bill.reset_index()
GB = B.set_index('id')
GL['trouble'] = GL.bill.map(lambda i: int(GB.loc[i, FLAGS].sum() > 0)); GL['f_493'] = GL.bill.map(GB.f_493)
def gap_boot(d):
    # opposition minus government anger, rows pooled, bootstrap clustered by bill
    bills = d.bill.unique()
    if d.side.nunique() < 2 or len(bills) < 3: return None
    est = lambda x: x[x.side == 'opposition'].g.mean() - x[x.side == 'gouvernement'].g.mean()
    bs = []
    for _ in range(1000):
        pick = RNG.choice(bills, len(bills)); x = pd.concat([d[d.bill == b_] for b_ in pick])
        if x.side.nunique() == 2: bs.append(est(x))
    return {'gap_pts': float(est(d) * 100), 'ci_pts': [float(np.percentile(bs, 2.5) * 100), float(np.percentile(bs, 97.5) * 100)],
            'n_opp': int((d.side == 'opposition').sum()), 'n_gov': int((d.side == 'gouvernement').sum()), 'n_bills': len(bills)}
groups = {'coverage': {ch: {'labelled_rows': int((GL.ch == ch).sum()), 'matched_rows': int(sum(1 for x in matched if x[1] == ch))} for ch in ['AN', 'SE']}}
for ch in ['AN', 'SE']:
    for lab, q in [('all', 'trouble >= 0'), ('trouble', 'trouble==1'), ('quiet', 'trouble==0'), ('f_493', 'f_493==1')]:
        groups[f'{ch}|{lab}'] = gap_boot(GL[(GL.ch == ch)].query(q))
groups['by_bill'] = grp_bill.to_dict('records')

# ---------------------------------------------------------------- 2. outcome categories (bill level, one chamber at a time)
def perm_diff(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    if len(x) < 2 or len(y) < 2: return None
    obs = x.mean() - y.mean(); z = np.concatenate([x, y]); k = len(x)
    perm = np.array([(lambda p: p[:k].mean() - p[k:].mean())(RNG.permutation(z)) for _ in range(NPERM)])
    bx = RNG.choice(x, (4000, len(x))).mean(1) - RNG.choice(y, (4000, len(y))).mean(1)
    return {'diff': float(obs), 'p': float((np.abs(perm) >= abs(obs)).mean()), 'ci': [float(np.percentile(bx, 2.5)), float(np.percentile(bx, 97.5))],
            'n1': int(len(x)), 'n0': int(len(y)), 'm1': float(x.mean()), 'm0': float(y.mean())}
MET = {'g_shock': 'choc de colère', 'g_tshock': 'choc de colère contre le même sujet', 'g_dshock': 'choc de colère, tous discours des jours de débat', 'v_shock': 'choc de valence',
       'a_shock': 'choc d\'arousal', 'per_day': 'discours par jour de débat', 'share': 'part des discours du jour', 'day_volume_ratio': 'volume du jour / ordinaire'}
cats = {}
for ch in ['AN', 'SE']:
    X = P[(P.ch == ch) & (P.country == 'FR')]
    for f in FLAGS:
        for met in MET:
            cats[f'{ch}|{f}|vs_quiet|{met}'] = perm_diff(X[X[f] == 1][met], X[X.quiet == 1][met])
            cats[f'{ch}|{f}|vs_rest|{met}'] = perm_diff(X[X[f] == 1][met], X[X[f] == 0][met])
    X2 = X.assign(trouble=(X.quiet == 0).astype(int))
    for met in MET:
        cats[f'{ch}|any_trouble|vs_quiet|{met}'] = perm_diff(X2[X2.trouble == 1][met], X2[X2.trouble == 0][met])
    ok = X.shuttle_days.notna() & X.g_shock.notna()
    cats[f'{ch}|shuttle_spearman'] = [float(v) for v in stats.spearmanr(X[ok].g_shock, X[ok].shuttle_days)] + [int(ok.sum())]
cats = {k: v for k, v in cats.items() if v is not None}

# ---------------------------------------------------------------- 3. first reading -> what came next
def auc_perm(score, lab):
    score, lab = np.asarray(score, float), np.asarray(lab, int); ok = ~np.isnan(score); score, lab = score[ok], lab[ok]
    if lab.sum() < 2 or (1 - lab).sum() < 2: return None
    auc = lambda s, l: stats.mannwhitneyu(s[l == 1], s[l == 0]).statistic / (l.sum() * (1 - l).sum())
    obs = auc(score, lab); perm = np.array([auc(score, RNG.permutation(lab)) for _ in range(5000)])
    return {'auc': float(obs), 'p': float((np.abs(perm - .5) >= abs(obs - .5)).mean()), 'n1': int(lab.sum()), 'n0': int((1 - lab).sum())}
F1 = S[(S.seg == 0) & (S.n > 0)].merge(B[['id', 'country'] + FLAGS], on='id')
F1 = F1[F1.country == 'FR'].copy()
F1['g_first'] = F1.g_shock_pre493.fillna(F1.g_shock) if 'g_shock_pre493' in F1 else F1.g_shock
F1['trouble'] = (F1[FLAGS].sum(1) > 0).astype(int)
nseg = B.set_index('id').readings.str.count(r'\|') + 1
F1['multi'] = F1.id.map(nseg) >= 2
lead = {}
for lab in FLAGS + ['trouble']:
    for met in ['g_first', 'v_shock', 'a_shock', 'per_day', 'day_volume_ratio']:
        lead[f'{lab}|{met}'] = auc_perm(F1[met], F1[lab])
        lead[f'{lab}|{met}|multi'] = auc_perm(F1[F1.multi][met], F1[F1.multi][lab])
lead = {k: v for k, v in lead.items() if v is not None}
# within bill: first vs last segment in the same chamber
evo = []
for (i, ch), g in S[(S.n >= 10)].groupby(['id', 'ch']):
    if len(g) >= 2 and g.g_shock.notna().sum() >= 2:
        g = g.sort_values('seg'); evo.append({'id': i, 'ch': ch, 'first': float(g.g_shock.iloc[0]), 'last': float(g.g_shock.iloc[-1])})
EVO = pd.DataFrame(evo)
evo_test = None
if len(EVO) >= 5:
    w = stats.wilcoxon(EVO['last'] - EVO['first']); evo_test = {'n': len(EVO), 'median_change': float((EVO['last'] - EVO['first']).median()), 'p': float(w.pvalue),
                                                                 'share_up': float(((EVO['last'] - EVO['first']) > 0).mean())}

# ---------------------------------------------------------------- 4. Assemblée vs Sénat on the same bills
both = P[P.country == 'FR'].pivot(index='id', columns='ch', values='g_shock').dropna()
starts = S.groupby('id').start.min()
both['post2022'] = [pd.Timestamp(starts[i]) >= pd.Timestamp('2022-06-19') for i in both.index]
both['gap'] = both.AN - both.SE
anse = {'n': len(both), 'spearman': [float(v) for v in stats.spearmanr(both.AN, both.SE)] if len(both) > 4 else None,
        'gap_pre': float(both[~both.post2022].gap.mean()), 'gap_post': float(both[both.post2022].gap.mean()) if both.post2022.any() else None,
        'n_pre': int((~both.post2022).sum()), 'n_post': int(both.post2022.sum()),
        'gap_test': perm_diff(both[both.post2022].gap, both[~both.post2022].gap)}
# raw levels too: the anger level itself, AN minus SE, pre vs post
lev = P[P.country == 'FR'].pivot(index='id', columns='ch', values='g').dropna().join(both.post2022)
anse['level_gap_pre'] = float((lev.AN - lev.SE)[~lev.post2022].mean()); anse['level_gap_post'] = float((lev.AN - lev.SE)[lev.post2022].mean()) if lev.post2022.any() else None

# ---------------------------------------------------------------- 5. US Congress
U = P[P.country == 'US'].copy()
us = {'bills': U[['id', 'end_kind', 'n', 'g_shock', 'g_tshock', 'per_day', 'day_volume_ratio']].to_dict('records')}
us['partisan_vs_bipartisan'] = perm_diff(U[U.end_kind == 'passed_partisan'].g_shock, U[U.end_kind == 'passed_bipartisan'].g_shock)
us['failed_vs_passed'] = perm_diff(U[U.end_kind == 'failed'].g_shock, U[U.end_kind.str.startswith('passed')].g_shock)

# ---------------------------------------------------------------- figures
def png(fig):
    buf = io.BytesIO(); fig.tight_layout(); fig.savefig(buf, format='png', dpi=130); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()
CATCOL = {'quiet': '#6b7a8f', 'f_493': '#d6402a', 'f_withdrawn': '#aa782c', 'f_rejet': '#8a63a8', 'f_cmp_fail': '#3a8c74', 'f_cc_heavy': '#3c65c7'}
def maincat(r):
    for f in ['f_withdrawn', 'f_493', 'f_rejet', 'f_cc_heavy', 'f_cmp_fail']:
        if r[f]: return f
    return 'quiet'
P['cat'] = P.apply(maincat, axis=1)
figs = {}
for ch in ['AN', 'SE']:
    X = P[(P.ch == ch) & (P.country == 'FR')].sort_values('g_shock')
    fig, axs = plt.subplots(1, 2, figsize=(11, max(3, .24 * len(X) + 1)), sharey=True)
    for ax, met, lab in [(axs[0], 'g_shock', 'choc de colère (écarts-types de la ligne de base)'), (axs[1], 'per_day', 'discours retenus par jour de débat')]:
        ax.barh(range(len(X)), X[met], color=[CATCOL[c] for c in X.cat]); ax.axvline(0, color='k', lw=.7); ax.set_xlabel(lab)
    axs[0].set_yticks(range(len(X)), [f"{t[:38]} ({i[-4:]})" for t, i in zip(X.title, X.id)], fontsize=7)
    for c, col in CATCOL.items(): axs[1].bar(0, 0, color=col, label=FLN[c])
    fig.legend(*axs[1].get_legend_handles_labels(), frameon=False, fontsize=7, loc='lower center', ncol=3); fig.suptitle(CHN[ch], fontsize=10); fig.subplots_adjust(bottom=.12)
    buf = io.BytesIO(); fig.tight_layout(rect=(0, .05, 1, 1)); fig.savefig(buf, format='png', dpi=130); plt.close(fig); figs[f'bills_{ch}'] = base64.b64encode(buf.getvalue()).decode()
fig, axs = plt.subplots(1, 3, figsize=(12, 3.2))
for ax, met in zip(axs, ['g_shock', 'g_tshock', 'per_day']):
    X = P[(P.ch == 'AN') & (P.country == 'FR')]
    for j, c in enumerate(CATCOL):
        y = X[X.cat == c][met].dropna()
        ax.scatter(np.full(len(y), j) + RNG.uniform(-.12, .12, len(y)), y, color=CATCOL[c], s=18)
        if len(y): ax.plot([j - .25, j + .25], [y.mean()] * 2, color='k', lw=1.5)
    ax.set_xticks(range(len(CATCOL)), ['sans incident', '49.3', 'retiré', 'rejet', 'forte censure', 'CMP échouée'], rotation=30, fontsize=7)
    ax.set_title(f'Assemblée : {MET[met]}', fontsize=9); ax.axhline(0, color='k', lw=.5)
figs['cats'] = png(fig)
fig, ax = plt.subplots(figsize=(5, 4))
ax.scatter(both.SE, both.AN, c=['#d6402a' if p else '#3c65c7' for p in both.post2022], s=22)
for i, r in both.iterrows(): ax.annotate(i, (r.SE, r.AN), fontsize=6)
lim = [min(both.min(numeric_only=True)[['AN', 'SE']].min(), -.1) - .05, max(both.max(numeric_only=True)[['AN', 'SE']].max(), .1) + .05]
ax.plot(lim, lim, color='#999', lw=.7, ls='--'); ax.set_xlabel('choc de colère au Sénat'); ax.set_ylabel('choc de colère à l\'Assemblée')
ax.set_title('Même texte, deux chambres (rouge : après juin 2022)', fontsize=9); figs['anse'] = png(fig)
fig, ax = plt.subplots(figsize=(6, 3.4))
y = F1.sort_values('g_first')
ax.barh(range(len(y)), y.g_first, color=['#d6402a' if t else '#6b7a8f' for t in y.trouble]); ax.axvline(0, color='k', lw=.6)
ax.set_yticks(range(len(y)), [f"{i} ({c})" for i, c in zip(y.id, y.ch)], fontsize=6)
ax.set_xlabel('choc de colère en première lecture (avant tout 49.3)'); ax.set_title('Rouge : incident ensuite (49.3, rejet, retrait, CMP échouée, censure forte)', fontsize=8)
figs['lead'] = png(fig)

# ---------------------------------------------------------------- results.json
def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if np.isnan(o) else round(float(o), 5)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
R = {'n_sub': con.execute("SELECT source, count(*) FROM sub GROUP BY 1").fetchall(), 'segments': S.drop(columns=[]).to_dict('records'),
     'bills': P.drop(columns=['title']).to_dict('records'), 'categories': cats, 'lead': lead, 'evolution': EVO.to_dict('records'), 'evolution_test': evo_test,
     'an_vs_se': anse, 'groups': groups, 'us': us, 'daylog': daylog, 'samples': samples,
     'match_summary': {ch: {'segments': int((S.ch == ch).sum()), 'segments_matched': int(((S.ch == ch) & (S.n > 0)).sum()),
                            'median_share': float(S[(S.ch == ch) & (S.n > 0)].share.median()), 'median_n': float(S[(S.ch == ch) & (S.n > 0)].n.median())}
                       for ch in CH}}
json.dump(clean(R), open(O / 'results.json', 'w'), ensure_ascii=False, indent=1, default=str)
print('done', time.time() - T0)

# ---------------------------------------------------------------- HTML report (French)
ANSWER = "Non : sur 38 textes à l'Assemblée nationale et 41 au Sénat (2008-2026), la colère, la valence, l'arousal et l'attention mesurées dans les débats ne séparent aucune issue (49.3, rejet, retrait, échec de la commission mixte paritaire, forte censure du Conseil constitutionnel) des textes adoptés sans incident ; la tension d'un texte dépend de son sujet (sécurité, immigration, déchéance de nationalité), au même niveau dans les deux chambres (corrélation de 0,83)."  # written after reading the numbers below
f2 = lambda x, d=2: '' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:+.{d}f}' if isinstance(x, float) else str(x)
def cat_table(ch):
    h = ['<table><tr><th>Issue</th><th>Mesure</th><th>N avec</th><th>N sans incident</th><th>Moy. avec</th><th>Moy. sans incident</th><th>Écart</th><th>Intervalle de confiance à 95 % (bootstrap)</th><th>p (permutation)</th></tr>']
    for f in FLAGS + ['any_trouble']:
        for met in ['g_shock', 'g_tshock', 'g_dshock', 'v_shock', 'a_shock', 'per_day', 'day_volume_ratio']:
            r = cats.get(f'{ch}|{f}|vs_quiet|{met}')
            if not r: continue
            h.append(f"<tr><td>{FLN.get(f, 'un incident quelconque')}</td><td>{MET[met]}</td><td>{r['n1']}</td><td>{r['n0']}</td><td>{r['m1']:.2f}</td><td>{r['m0']:.2f}</td>"
                     f"<td><b>{r['diff']:+.2f}</b></td><td>[{r['ci'][0]:+.2f} ; {r['ci'][1]:+.2f}]</td><td>{r['p']:.2f}</td></tr>")
    return ''.join(h) + '</table>'
def bill_table():
    X = P.sort_values(['country', 'ch', 'g_shock'], ascending=[True, True, False])
    h = ['<table class="small"><tr><th>Texte</th><th>Chambre</th><th>Issue</th><th>Discours</th><th>Jours</th><th>Part du jour</th><th>Volume / ordinaire</th>'
         '<th>Choc colère</th><th>Choc colère même sujet</th><th>Choc valence</th><th>Choc arousal</th><th>Navette (jours)</th></tr>']
    for _, r in X.iterrows():
        iss = ', '.join(FLN[f] for f in FLAGS if r[f]) or ('adopté sans incident' if r.country == 'FR' else r.end_kind)
        h.append(f"<tr><td>{r.title}</td><td>{r.ch}</td><td>{iss}</td><td>{r.n}</td><td>{r.n_days}</td><td>{r.share:.0%}</td><td>{r.day_volume_ratio:.2f}</td>"
                 f"<td>{f2(r.g_shock)}</td><td>{f2(r.g_tshock)}</td><td>{f2(r.v_shock)}</td><td>{f2(r.a_shock)}</td><td>{'' if np.isnan(r.shuttle_days) else int(r.shuttle_days)}</td></tr>")
    return ''.join(h) + '</table>'
def lead_table():
    h = ['<table><tr><th>Ce qui arrive ensuite</th><th>Mesure en première lecture</th><th>N oui</th><th>N non</th><th>AUC</th><th>p</th></tr>']
    for k, r in lead.items():
        lab, met, *mu = k.split('|')
        if mu: continue
        h.append(f"<tr><td>{FLN.get(lab, 'un incident quelconque')}</td><td>{ {'g_first': 'choc de colère (avant 49.3)', 'v_shock': 'choc de valence', 'a_shock': 'choc d arousal', 'per_day': 'discours par jour', 'day_volume_ratio': 'volume du jour'}[met]}</td>"
                 f"<td>{r['n1']}</td><td>{r['n0']}</td><td><b>{r['auc']:.2f}</b></td><td>{r['p']:.2f}</td></tr>")
    return ''.join(h) + '</table>'
src_rows = ''.join(f"<li><b>{r.title}</b> : " + ' ; '.join(f'<a href="{u.strip()}">{u.strip()[:70]}</a>' for u in str(r.sources).split(';') if u.strip().startswith('http')) + '</li>'
                   for _, r in B.iterrows())
ms = R['match_summary']
GLAB = {'all': 'tous', 'trouble': 'avec incident', 'quiet': 'sans incident', 'f_493': 'avec 49.3'}
grp_rows = ''.join(f"<tr><td>{ch}</td><td>{GLAB[l]}</td><td><b>{r['gap_pts']:+.2f}</b></td><td>[{r['ci_pts'][0]:+.2f} ; {r['ci_pts'][1]:+.2f}]</td><td>{r['n_opp']}</td><td>{r['n_gov']}</td><td>{r['n_bills']}</td></tr>"
                   for ch in ['AN'] for l in GLAB if (r := groups.get(f'{ch}|{l}')))
us_rows = ''.join(f"<tr><td>{r['id']}</td><td>{r['end_kind']}</td><td>{r['n']}</td><td>{f2(r['g_shock'])}</td><td>{f2(r['g_tshock'])}</td><td>{r['per_day']:.1f}</td></tr>" for r in us['bills'])
def usline(k, lab):
    r = us.get(k); return f"<li>{lab} : écart {r['diff']:+.2f} (N {r['n1']} contre {r['n0']}, p = {r['p']:.2f}).</li>" if r else ''
html = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sort des textes</title><style>
:root{{--bg:#fbfaf7;--fg:#1d1d1f;--mut:#6b6b70;--line:#e3e1db;--acc:#3c65c7}}
@media (prefers-color-scheme:dark){{:root{{--bg:#16171a;--fg:#ececee;--mut:#a0a0a8;--line:#2e3036;--acc:#8fa9ec}} img{{background:#fff}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:24px 16px}}
h1{{font-size:26px;margin:0 0 8px}} h2{{font-size:19px;margin-top:36px;border-top:1px solid var(--line);padding-top:16px}}
.answer{{font-size:18px;border-left:4px solid var(--acc);padding:8px 14px;margin:16px 0}}
table{{border-collapse:collapse;width:100%;margin:10px 0;font-size:13px;display:block;overflow-x:auto}} th,td{{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left;white-space:nowrap}}
table.small{{font-size:12px}} .mut{{color:var(--mut)}} img{{max-width:100%;height:auto}} li{{margin:3px 0}}
</style></head><body>
<h1>Ce que la tension parlementaire disait du sort des textes</h1>
<p class="mut">Hi!ckathon, test rétrospectif sur données réelles. Assemblée nationale jusqu'au 7 juin 2024, Sénat jusqu'en 2026. Échantillon de discours, pas l'intégralité.</p>
<div class="answer">{ANSWER}</div>

<h2>Méthode en six phrases</h2>
<ul>
<li>Lignes retenues : discours substantiels (plus de 5 mots, pas de vidéo, pas de procédure, au moins un mot du lexique émotionnel du National Research Council du Canada (NRC)), comme dans trends.py.</li>
<li>Colère = part des mots négatifs à forte activation (ctx_negative_high_arousal_fraction). Valence et arousal = moyennes NRC.</li>
<li>Un discours est rattaché à un texte s'il tombe un jour de séance du texte dans la bonne chambre et contient un mot clé du texte. Un jour ne compte que si au moins 3 discours et 10 % des discours du jour touchent ces mots clés.</li>
<li>Choc = moyenne du texte moins la moyenne de la chambre sur les 365 jours précédents, à même mélange de longueurs, en écarts-types d'un discours. Le choc « même sujet » prend comme base les discours de l'année précédente sur les mêmes mots clés.</li>
<li>Attention = discours retenus par jour de débat, part des discours du jour, et volume du jour rapporté au volume ordinaire de la chambre.</li>
<li>Tests : écart de moyennes entre textes, permutation (20 000 tirages) et intervalle de confiance bootstrap. Un texte = une observation par chambre.</li>
</ul>

<h2>Bruit du rattachement</h2>
<ul>
<li>Assemblée : {ms['AN']['segments_matched']} lectures sur {ms['AN']['segments']} trouvées dans les données, {ms['AN']['median_n']:.0f} discours retenus en médiane, {ms['AN']['median_share']:.0%} des discours des jours retenus.</li>
<li>Sénat : {ms['SE']['segments_matched']} lectures sur {ms['SE']['segments']}, {ms['SE']['median_n']:.0f} discours en médiane, {ms['SE']['median_share']:.0%} des discours du jour.</li>
<li>Lecture de 10 discours tirés au hasard par texte : environ 9 sur 10 portent bien sur le texte côté français. Les erreurs viennent des jours partagés avec un autre texte (immigration 2023 au Sénat chevauche le budget de la Sécurité sociale) et des mots clés larges (« étranger », « police »).</li>
<li>Les séances courtes (lecture définitive, vote sur un 49.3, motion de censure) disparaissent souvent : trop peu de discours dans l'échantillon.</li>
</ul>

<h2>1. Les textes un par un</h2>
<img src="data:image/png;base64,{figs['bills_AN']}"><img src="data:image/png;base64,{figs['bills_SE']}">
{bill_table()}

<h2>2. Tension et attention selon l'issue</h2>
<p>Chaque issue est comparée aux textes adoptés sans incident (ni 49.3, ni rejet, ni retrait, ni CMP échouée, ni forte censure, ni motion de censure). Un texte peut avoir plusieurs issues. Petits effectifs : un écart doit dépasser environ 0,2 écart-type pour sortir du bruit.</p>
<img src="data:image/png;base64,{figs['cats']}">
<h3>Assemblée nationale</h3>{cat_table('AN')}
<h3>Sénat</h3>{cat_table('SE')}
<p>Durée de la navette contre choc de colère (Spearman) : Assemblée rho = {cats['AN|shuttle_spearman'][0]:+.2f}, p = {cats['AN|shuttle_spearman'][1]:.2f}, N = {cats['AN|shuttle_spearman'][2]} ; Sénat rho = {cats['SE|shuttle_spearman'][0]:+.2f}, p = {cats['SE|shuttle_spearman'][1]:.2f}, N = {cats['SE|shuttle_spearman'][2]}.</p>

<h2>3. La première lecture annonçait-elle la suite ?</h2>
<p>Première lecture de chaque texte, coupée avant le premier 49.3 quand il y en a un. L'aire sous la courbe (AUC) est la probabilité qu'un texte qui connaîtra l'incident ait une valeur plus haute qu'un texte qui ne le connaîtra pas (0,5 = hasard).</p>
<img src="data:image/png;base64,{figs['lead']}">
{lead_table()}
<p>De la première à la dernière lecture dans une même chambre : {evo_test['n'] if evo_test else 0} cas, variation médiane du choc de colère {f2(evo_test['median_change']) if evo_test else ''}, hausse dans {evo_test['share_up']:.0%} des cas, p (Wilcoxon) = {evo_test['p']:.2f}.</p>

<h2>4. Sénat contre Assemblée sur les mêmes textes</h2>
<img src="data:image/png;base64,{figs['anse']}">
<ul>
<li>{anse['n']} textes présents dans les deux chambres. Corrélation des chocs (Spearman) : {anse['spearman'][0]:+.2f}, p = {anse['spearman'][1]:.2f}.</li>
<li>Écart de choc Assemblée moins Sénat : {anse['gap_pre']:+.2f} avant juin 2022 (N = {anse['n_pre']}), {f2(anse['gap_post'])} après (N = {anse['n_post']}).</li>
<li>Écart de niveau brut de colère (points de part de mots) Assemblée moins Sénat : {anse['level_gap_pre']*100:+.2f} avant, {(anse['level_gap_post'] or 0)*100:+.2f} après.</li>
</ul>

<h2>4 bis. Majorité contre opposition sur les textes</h2>
<p>Étiquettes de groupe tirées des seules données (déclarations « au nom du groupe », applaudissements), fichier partis/rows_labelled.parquet. Couverture faible : {groups['coverage']['AN']['labelled_rows']} discours étiquetés sur {groups['coverage']['AN']['matched_rows']} retenus à l'Assemblée, {groups['coverage']['SE']['labelled_rows']} sur {groups['coverage']['SE']['matched_rows']} au Sénat (trop peu, Sénat non montré). Les écarts sont en points de part de mots ; le niveau moyen de colère des textes à l'Assemblée est de {P[P.ch == 'AN'].g.mean()*100:.1f} points. Indice à confirmer : l'opposition paraît plus en colère que la majorité sur les textes à incident, pas sur les textes sans incident, mais avec moins de 150 discours.</p>
<table><tr><th>Chambre</th><th>Textes</th><th>Écart de colère opposition moins majorité (points)</th><th>Intervalle 95 % (bootstrap par texte)</th><th>N opposition</th><th>N majorité</th><th>N textes</th></tr>{grp_rows}</table>

<h2>5. Congrès des États-Unis, test séparé</h2>
<p>Chambres mélangées dans les données. Mots clés plus ambigus : environ 7 discours sur 10 portent sur le texte.</p>
<table><tr><th>Texte</th><th>Issue</th><th>Discours</th><th>Choc colère</th><th>Choc colère même sujet</th><th>Discours par jour</th></tr>{us_rows}</table>
<ul>{usline('partisan_vs_bipartisan', 'Adopté sur une ligne partisane contre adopté par les deux partis')}{usline('failed_vs_passed', 'Échoué contre adopté')}</ul>

<h2>Ce qui reste incertain</h2>
<ul>
<li>Le lexique mesure le vocabulaire autant que l'émotion : un texte sur la sécurité ou l'immigration parle de violence, de menace et de crime, donc il « paraît » en colère même dans un débat calme. Le choc « même sujet » corrige en partie.</li>
<li>L'échantillon contient environ un discours sur dix : les séances courtes (votes sur un 49.3, motions de censure) ne laissent presque aucune trace.</li>
<li>Le rattachement par mots clés manque les discours sur les amendements qui ne nomment pas le sujet.</li>
<li>Les issues ne sont pas indépendantes : 49.3, motion de censure et budget vont ensemble, et les budgets sont des débats techniques, peu chargés en mots émotionnels.</li>
<li>Dates de séance et issues vérifiées sur les dossiers législatifs publics (liste ci-dessous) ; les jours de débat sont en plus confirmés par le pic de mots clés dans les données.</li>
</ul>

<h2>Sources des textes</h2><ul class="small">{src_rows}</ul>
<p class="mut">Fichiers : sort_textes.py, bills.csv, results.json. Généré le {time.strftime('%d/%m/%Y')}.</p>
</body></html>"""
open(O / 'sort_textes.html', 'w').write(html)
assert '\u2014' not in html
print('html', time.time() - T0)
