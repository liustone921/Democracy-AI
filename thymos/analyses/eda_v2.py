"""Hi!ckathon 7, EDA v2. Computes every number of report.html into results.json + fig/*.png + data_real.js.

Order: python -I prep.py test italy train ; python tag.py test italy train ; python -I eda_v2.py ; python -I report.py
Train = cache/train.parquet (override with EDA_TRAIN=cache/test.parquet for a dry run).
Test is used ONLY for feature distributions (Q2 overlap of texts, Q3 shift, Q4 fallback profile), never for targets.
"""
import json, os, re, unicodedata, pathlib, time
import duckdb, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

T0 = time.time()
D = pathlib.Path('/Users/magloireguillet/Downloads/hackathon'); W = D / 'eda-v2'; CACHE = W / 'cache'; F = W / 'fig'
F.mkdir(exist_ok=True)
TRAIN = os.environ.get('EDA_TRAIN', 'cache/train.parquet'); TRAIN_TAGS = TRAIN.replace('.parquet', '_tags.parquet')
V3 = pathlib.Path('/Users/magloireguillet/Downloads/human_ratings_v3.csv')
SEED = 7
R = {}
con = duckdb.connect(); con.execute("SET threads=8; SET memory_limit='9GB'")
SRC = ['assemblee', 'senat', 'italia', 'uk_commons', 'us_congress']
COL = {'assemblee': '#3c65c7', 'senat': '#8a63a8', 'italia': '#3a8c74', 'uk_commons': '#aa782c', 'us_congress': '#d6402a'}
NAME = {'assemblee': 'Assemblée', 'senat': 'Sénat', 'italia': 'Camera (Italie)', 'uk_commons': 'Commons', 'us_congress': 'Congress'}
THEMES = ["economy", "finance", "social", "immigration", "europe", "climate", "health", "institutions", "defense", "digital"]
TNAME = dict(zip(THEMES, ["Économie", "Finances publiques", "Retraites, social", "Immigration", "Europe", "Climat, énergie",
                          "Santé", "Institutions", "International, défense", "Numérique, IA"]))
LB = """CASE WHEN n_words<=3 THEN '1-3' WHEN n_words<=10 THEN '4-10' WHEN n_words<=30 THEN '11-30'
        WHEN n_words<=100 THEN '31-100' ELSE '100+' END"""
BINS = ['1-3', '4-10', '11-30', '31-100', '100+']
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 110,
                     'axes.grid': True, 'grid.alpha': .25})

for name, path, tags in [('tr', W / TRAIN, W / TRAIN_TAGS), ('te', CACHE / 'test.parquet', CACHE / 'test_tags.parquet'),
                         ('it', CACHE / 'italy.parquet', CACHE / 'italy_tags.parquet')]:
    con.execute(f"""CREATE VIEW {name} AS SELECT p.*, t.category, t.theme, {LB} AS lenbin,
        (nrc_hit_count_log = 0) AS nohit, (n_words <= 5 OR is_video) AS short5,
        category IN ('chair_procedural','formula_opinion','placeholder') AS procedural
        FROM '{path}' p JOIN '{tags}' t USING (id)""")
FEATS = [c for c in con.execute("SELECT * FROM te LIMIT 0").df().columns
         if c not in ('id', 'source', 'clean_text', 'date', 'year', 'norm_text', 'n_words', 'is_video', 'category',
                      'theme', 'lenbin', 'nohit', 'short5', 'procedural')]
assert len(FEATS) == 214, len(FEATS)
FAM = pd.read_excel(D / 'Features_dictionary_EN_FR.xlsx', sheet_name='English').set_index('Exact column')['Family'].to_dict()
R['n'] = {k: con.execute(f"SELECT count(*) FROM {k}").fetchone()[0] for k in ('tr', 'te', 'it')}
R['n_by_source'] = con.execute("SELECT source, count(*) FROM tr GROUP BY 1 ORDER BY 1").fetchall()

def savefig(fig, name):
    fig.tight_layout(); fig.savefig(F / f'{name}.png', dpi=130); plt.close(fig)

# ---------------------------------------------------------------- Q1 proxies: what explains them, where it is hard
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
print('Q1', time.time() - T0)
cols = ', '.join(f'"{c}"::FLOAT AS "{c}"' for c in FEATS)
S = con.execute(f"SELECT source, lenbin, n_words, nohit, {cols} FROM tr USING SAMPLE 300000 ROWS (reservoir, {SEED})").df()
R['q1_sample'] = len(S)
nohit_cell = (S.groupby(['source', 'lenbin']).nohit.mean() * 100).round(1)
R['q1_nohit_by_bin'] = (S.groupby('lenbin').nohit.mean() * 100).round(1).reindex(BINS).to_dict()
H = S[~S.nohit].reset_index(drop=True)
rng = np.random.default_rng(SEED); is_te = rng.random(len(H)) < .3
nonleak = [c for c in FEATS if FAM.get(c) in ('A', 'D', 'F', 'G')]          # no NRC (B), no ctx (H)
spear = {}
for tgt in ('nrc_V_mean', 'nrc_A_mean'):
    rk = H[FEATS].rank()
    s = rk.corrwith(rk[tgt]).drop(tgt).abs().sort_values(ascending=False)
    spear[tgt] = [(c, FAM.get(c), round(float(H[[c, tgt]].corr('spearman').iloc[0, 1]), 3)) for c in s.index[:12]]
    spear[tgt + '_nonleak'] = [(c, FAM.get(c), round(float(H[[c, tgt]].corr('spearman').iloc[0, 1]), 3))
                               for c in s.index if c in nonleak][:8]
R['q1_spearman'] = spear
fam_r2, cell_r2 = {}, {}
sets = {'A texte': [c for c in FEATS if FAM.get(c) == 'A'], 'D GloVe': [c for c in FEATS if FAM.get(c) == 'D'],
        'G anglais': [c for c in FEATS if FAM.get(c) == 'G'], 'F natif': [c for c in FEATS if FAM.get(c) == 'F'],
        'A+D+F+G (sans NRC ni ctx)': nonleak, 'H ctx seul': [c for c in FEATS if FAM.get(c) == 'H']}
for tgt in ('nrc_V_mean', 'nrc_A_mean'):
    fam_r2[tgt] = {}
    for k, fs in sets.items():
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=.08, random_state=SEED)
        m.fit(H.loc[~is_te, fs], H.loc[~is_te, tgt]); p = m.predict(H.loc[is_te, fs])
        fam_r2[tgt][k] = round(r2_score(H.loc[is_te, tgt], p), 3)
        if k.startswith('A+D'):
            ev = H.loc[is_te, ['source', 'lenbin', tgt]].assign(p=p)
            cell_r2[tgt] = {f'{s}|{b}': (round(r2_score(g[tgt], g.p), 3), int(len(g)), round(float(g[tgt].std()), 4),
                                         round(float(np.sqrt(((g[tgt] - g.p) ** 2).mean())), 4))
                            for (s, b), g in ev.groupby(['source', 'lenbin']) if len(g) > 50}
            R[f'q1_rmse_by_bin_{tgt}'] = {b: round(float(np.sqrt(((g[tgt] - g.p) ** 2).mean())), 4) for b, g in ev.groupby('lenbin')}
            R[f'q1_r2_by_bin_{tgt}'] = {b: round(r2_score(g[tgt], g.p), 3) for b, g in ev.groupby('lenbin')}
            R[f'q1_r2_by_src_{tgt}'] = {s: round(r2_score(g[tgt], g.p), 3) for s, g in ev.groupby('source')}
R['q1_family_r2'] = fam_r2; R['q1_cell_r2'] = cell_r2
R['q1_nohit_cell'] = {f'{s}|{b}': v for (s, b), v in nohit_cell.items()}
R['q1_std_by_bin'] = {t: H.groupby('lenbin')[t].std().round(4).reindex(BINS).to_dict() for t in ('nrc_V_mean', 'nrc_A_mean')}
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
srcs_tr = [s for s in SRC if s in set(S.source)]
for ax, tgt in zip(axs, ('nrc_V_mean', 'nrc_A_mean')):
    m = np.array([[cell_r2[tgt].get(f'{s}|{b}', (np.nan,))[0] for b in BINS] for s in srcs_tr])
    im = ax.imshow(m, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    for i in range(len(srcs_tr)):
        for j in range(len(BINS)):
            nh = R['q1_nohit_cell'].get(f'{srcs_tr[i]}|{BINS[j]}', np.nan)
            ax.text(j, i, f'{m[i, j]:.2f}\n{nh:.0f}% vide', ha='center', va='center', fontsize=7,
                    color='white' if m[i, j] > .6 else 'black')
    ax.set_xticks(range(len(BINS)), BINS); ax.set_yticks(range(len(srcs_tr)), [NAME[s] for s in srcs_tr]); ax.grid(False)
    ax.set_title(f'R² de {tgt} sans NRC ni ctx, par longueur (mots)'); ax.set_xlabel('mots')
savefig(fig, 'q1_r2_cells')
del S, H

# ---------------------------------------------------------------- Q2 duplicates and formulaic short texts
print('Q2', time.time() - T0)
def nk(t):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', t or '').lower()).strip()
tr_txt = con.execute("SELECT clean_text, n_words, source, procedural, category, nrc_V_mean, nrc_A_mean, ctx_negative_high_arousal_fraction AS neg, nohit FROM tr").df()  # one query: row order must match
tr_norm = [nk(t) for t in tr_txt.clean_text]
tr_counts = pd.Series(tr_norm).value_counts()
tr_set = set(tr_counts.index)
te_txt = con.execute("SELECT id, source, clean_text, n_words, lenbin FROM te").df()
te_txt['k'] = [nk(t) for t in te_txt.clean_text]
te_txt['in_train'] = te_txt.k.isin(tr_set)
R['q2_share_test_in_train'] = round(float(te_txt.in_train.mean() * 100), 2)
k2 = lambda k: re.sub(r'[^\w]+', ' ', k).strip()          # near-duplicate key: punctuation dropped
tr_set2 = {k2(k) for k in tr_set}
te_txt['k2'] = te_txt.k.map(k2); te_txt['near_in_train'] = te_txt.k2.isin(tr_set2)
R['q2_share_test_near_in_train'] = round(float(te_txt.near_in_train.mean() * 100), 2)
R['q2_near_in_train_by_source'] = (te_txt.groupby('source').near_in_train.mean() * 100).round(2).to_dict()
R['q2_short5_near_in_train_by_source'] = (te_txt[te_txt.n_words <= 5].groupby('source').near_in_train.mean() * 100).round(2).to_dict()
R['q2_test_dup_rows'] = round(float(te_txt.k.duplicated(keep=False).mean() * 100), 2)
R['q2_in_train_by_source'] = (te_txt.groupby('source').in_train.mean() * 100).round(2).to_dict()
R['q2_in_train_by_bin'] = (te_txt.groupby('lenbin').in_train.mean() * 100).round(2).reindex(BINS).to_dict()
te_txt['short5'] = te_txt.n_words <= 5
R['q2_short5_by_source'] = (te_txt.groupby('source').short5.mean() * 100).round(2).to_dict()
R['q2_short5_in_train_by_source'] = (te_txt[te_txt.short5].groupby('source').in_train.mean() * 100).round(2).to_dict()
R['q2_long_in_train'] = round(float(te_txt[te_txt.n_words > 30].in_train.mean() * 100), 2)
R['q2_train_dup_rows'] = round(float((tr_counts[tr_counts > 1].sum()) / len(tr_norm) * 100), 2)
# train proxy spread for the top 30 short test texts
trp = tr_txt.drop(columns=['clean_text'])
trp['k'] = tr_norm; trp['k2'] = [k2(k) for k in tr_norm]
del tr_txt, tr_norm
top = te_txt[te_txt.short5].groupby('k').agg(n_test=('id', 'size'), src=('source', lambda s: s.value_counts().index[0])) \
    .sort_values('n_test', ascending=False).head(30)
top['k2'] = top.index.map(k2)
st = trp[trp.k2.isin(top.k2)].groupby('k2').agg(n_train=('nohit', 'size'), nohit=('nohit', 'mean'),
     V=('nrc_V_mean', 'mean'), Vsd=('nrc_V_mean', 'std'), A=('nrc_A_mean', 'mean'), neg=('neg', 'mean'))
top = top.join(st, on='k2').drop(columns='k2')
R['q2_top30'] = [dict(text=k, **{c: (None if pd.isna(v) else (round(float(v), 3) if isinstance(v, float) else v))
                                 for c, v in r.items()}) for k, r in top.iterrows()]
R['q2_top30_share_test'] = round(float(top.n_test.sum() / len(te_txt) * 100), 2)
fig, ax = plt.subplots(figsize=(10, 3.2))
xs = np.arange(len(BINS)); w = .16
for i, s in enumerate([s for s in SRC if s in set(te_txt.source)]):
    g = te_txt[te_txt.source == s].groupby('lenbin').in_train.mean().reindex(BINS) * 100
    ax.bar(xs + (i - 1.5) * w, g.values, w, color=COL[s], label=NAME[s])
ax.set_xticks(xs, BINS); ax.set_xlabel('mots'); ax.set_ylabel('% des lignes test'); ax.legend(frameon=False)
ax.set_title('Lignes du test dont le texte normalisé existe déjà dans le train')
savefig(fig, 'q2_overlap')

# ---------------------------------------------------------------- Q4 the 13.2 % fallback group of v3
print('Q4', time.time() - T0)
v3 = pd.read_csv(V3, dtype={'id': str})
fbmask = (v3.valence_chunks_weighted_mean.round(6) == 0.485166) & (v3.arousal_chunks_weighted_mean.round(6) == 0.418416)
con.register('v3', v3.assign(fb=fbmask)[['id', 'fb']])
prof = con.execute("""SELECT fb, count(*) n, avg(nohit::INT)*100 nohit, avg((n_words<=3)::INT)*100 le3,
    avg((n_words<=5)::INT)*100 le5, median(n_words) med_words, avg(procedural::INT)*100 proc, avg((category='reaction')::INT)*100 reac,
    avg(is_video::INT)*100 video FROM te JOIN v3 USING (id) GROUP BY fb ORDER BY fb""").df()
R['q4_profile'] = prof.round(2).to_dict('records')
R['q4_fb_share'] = round(float(fbmask.mean() * 100), 2)
R['q4_fb_by_source'] = con.execute("SELECT source, avg(fb::INT)*100 FROM te JOIN v3 USING (id) GROUP BY 1 ORDER BY 1").fetchall()
xt = con.execute("SELECT nohit, fb, count(*) FROM te JOIN v3 USING (id) GROUP BY ALL ORDER BY ALL").fetchall()
R['q4_crosstab_nohit_fb'] = xt
R['q4_fb_lenbin'] = con.execute(f"SELECT lenbin, avg(fb::INT)*100, count(*) FROM te JOIN v3 USING (id) GROUP BY 1").fetchall()
fbk = te_txt.merge(v3.assign(fb=fbmask)[['id', 'fb']], on='id')
R['q4_fb_top_texts'] = fbk[fbk.fb].k.value_counts().head(15).to_dict()
R['q4_fb_in_train'] = round(float(fbk[fbk.fb].in_train.mean() * 100), 2)
R['q4_fb_distinct_texts'] = int(fbk[fbk.fb].k.nunique())
# train rows that look like them: same profile cells (source x lenbin x nohit)
cells = con.execute("""SELECT source, category, avg(fb::INT) fbshare, count(*) n FROM te JOIN v3 USING (id)
    GROUP BY ALL ORDER BY ALL""").df()
R['q4_fb_cells'] = cells.round(3).to_dict('records')
like = con.execute("""SELECT source, lenbin, count(*) n, avg(nohit::INT)*100 nohit,
    stddev(nrc_V_mean) FILTER (WHERE NOT nohit) v_sd, stddev(nrc_A_mean) FILTER (WHERE NOT nohit) a_sd,
    avg(nrc_V_mean) FILTER (WHERE NOT nohit) v_mu, avg(nrc_A_mean) FILTER (WHERE NOT nohit) a_mu,
    quantile_cont(nrc_V_mean, .1) FILTER (WHERE NOT nohit) v10, quantile_cont(nrc_V_mean, .9) FILTER (WHERE NOT nohit) v90,
    quantile_cont(nrc_A_mean, .1) FILTER (WHERE NOT nohit) a10, quantile_cont(nrc_A_mean, .9) FILTER (WHERE NOT nohit) a90
    FROM tr WHERE source IN ('assemblee','senat') AND category = 'chair_procedural' GROUP BY ALL ORDER BY ALL""").df()
R['q4_train_short_spread'] = like.round(4).to_dict('records')
# how much of the spread a per-text mean explains among short train rows with hits (constant vs lookup)
sh = trp[trp.source.isin(['assemblee', 'senat']) & (trp.category == 'chair_procedural') & (~trp.nohit)]
for t in ('nrc_V_mean', 'nrc_A_mean'):
    tot = float(((sh[t] - sh[t].mean()) ** 2).mean())
    within = float(((sh[t] - sh.groupby('k')[t].transform('mean')) ** 2).mean())
    R[f'q4_short_textmean_r2_{t}'] = round(1 - within / tot, 3)
    R[f'q4_short_const_rmse_{t}'] = round(float(np.sqrt(((sh[t] - (0.485166 if 'V' in t else 0.418416)) ** 2).mean())), 4)
    R[f'q4_short_sd_{t}'] = round(float(sh[t].std()), 4)
R['q4_short_hit_rows'] = int(len(sh))
R['q4_proc_sd_by_source'] = sh.groupby('source')[['nrc_V_mean', 'nrc_A_mean']].std().round(4).to_dict()
R['q4_proc_mean_by_source'] = sh.groupby('source')[['nrc_V_mean', 'nrc_A_mean']].mean().round(4).to_dict()
R['q4_proc_distinct_texts'] = int(sh.k.nunique())
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
for ax, t, c0 in zip(axs, ('nrc_V_mean', 'nrc_A_mean'), (0.485166, 0.418416)):
    for s in ['assemblee', 'senat']:
        x = con.execute(f"SELECT {t} FROM tr WHERE source='{s}' AND category='chair_procedural' AND NOT nohit USING SAMPLE 30000 ROWS").df()[t]
        ax.hist(x, bins=60, range=(0, 1), histtype='step', color=COL[s], label=NAME[s], density=True)
    ax.axvline(c0, color='k', ls='--', lw=1); ax.set_title(f'{t}, tours de présidence français du train')
    ax.text(c0 + .01, ax.get_ylim()[1] * .9, 'constante v3', fontsize=7)
axs[0].legend(frameon=False, fontsize=7)
savefig(fig, 'q4_short_spread')
del trp, sh, te_txt, fbk

# ---------------------------------------------------------------- Q3 train vs test shift per source
print('Q3', time.time() - T0)
agg = ', '.join(f'avg("{c}") AS "m_{c}", stddev("{c}") AS "s_{c}"' for c in FEATS)
st_tr = con.execute(f"SELECT source, {agg} FROM tr GROUP BY 1").df().set_index('source')
st_te = con.execute(f"SELECT source, {agg} FROM te GROUP BY 1").df().set_index('source')
smd = {}
for s in st_te.index:
    d = {}
    for c in FEATS:
        sd = np.sqrt((st_tr.loc[s, f's_{c}'] ** 2 + st_te.loc[s, f's_{c}'] ** 2) / 2)
        d[c] = float((st_te.loc[s, f'm_{c}'] - st_tr.loc[s, f'm_{c}']) / sd) if sd and sd > 0 else 0.0
    smd[s] = pd.Series(d)
smd = pd.DataFrame(smd)
R['q3_max_abs_smd'] = smd.abs().max().round(4).to_dict()
R['q3_n_above_005'] = (smd.abs() > .05).sum().to_dict()
R['q3_top15'] = {s: [(c, round(v, 4)) for c, v in smd[s].reindex(smd[s].abs().sort_values(ascending=False).index[:15]).items()]
                 for s in smd.columns}
topf = smd.abs().max(axis=1).sort_values(ascending=False).index[:15]
fig, ax = plt.subplots(figsize=(9, 4.6))
m = smd.loc[topf, [s for s in SRC if s in smd.columns]]
lim = max(.05, float(np.abs(m.values).max()))
im = ax.imshow(m.values, cmap='RdBu_r', vmin=-lim, vmax=lim, aspect='auto'); ax.grid(False)
ax.set_yticks(range(len(topf)), topf, fontsize=7); ax.set_xticks(range(m.shape[1]), [NAME[s] for s in m.columns])
for i in range(m.shape[0]):
    for j in range(m.shape[1]):
        ax.text(j, i, f'{m.values[i, j]:+.3f}', ha='center', va='center', fontsize=6.5)
ax.set_title('Écart moyen standardisé test moins train, 15 variables les plus décalées')
savefig(fig, 'q3_shift')

# ---------------------------------------------------------------- Q5 redundancy and source leakage
print('Q5', time.time() - T0)
S = con.execute(f"SELECT source, {cols} FROM tr USING SAMPLE 120000 ROWS (reservoir, {SEED})").df()
X = S[FEATS]
mode_share = X.apply(lambda c: c.value_counts(normalize=True, dropna=False).iloc[0])
R['q5_near_constant'] = mode_share[mode_share >= .99].round(4).sort_values(ascending=False).to_dict()
R['q5_mode_95'] = int((mode_share >= .95).sum())
corr = X.rank().corr().fillna(0).values
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
dist = 1 - np.abs(corr); np.fill_diagonal(dist, 0); dist = np.clip((dist + dist.T) / 2, 0, None)
lab = fcluster(linkage(squareform(dist, checks=False), 'average'), t=0.1, criterion='distance')
cl = pd.Series(lab, index=FEATS)
groups = [list(g.index) for _, g in cl.groupby(cl) if len(g) > 1]
groups.sort(key=len, reverse=True)
R['q5_clusters_09'] = groups[:15]; R['q5_n_clusters'] = int(cl.nunique()); R['q5_removable'] = int(len(FEATS) - cl.nunique())
lab8 = fcluster(linkage(squareform(dist, checks=False), 'average'), t=0.2, criterion='distance')
R['q5_n_clusters_08'] = int(len(set(lab8)))
def eta2(df, groups_col):
    g = df.groupby(groups_col)
    tot = df[FEATS].var(ddof=0) * len(df)
    between = sum((len(x) * (x[FEATS].mean() - df[FEATS].mean()) ** 2) for _, x in g)
    return (between / tot).fillna(0)
# balanced: same number of rows per chamber (the smallest chamber of the train file in use), so no chamber dominates
nmin = min(2400, con.execute("SELECT min(c) FROM (SELECT count(*) c FROM tr GROUP BY source)").fetchone()[0])
S = pd.concat([con.execute(f"SELECT source, {cols} FROM tr WHERE source='{s}' USING SAMPLE {nmin} ROWS (reservoir, {SEED})").df()
               for s in SRC if s != 'italia'])
R['q5_eta2_rows_per_source'] = int(nmin)
e_all = eta2(S, 'source')
R['q5_eta2_source_top15'] = [(c, FAM.get(c), round(float(v), 3)) for c, v in e_all.sort_values(ascending=False).head(15).items()]
R['q5_eta2_ge_05'] = int((e_all >= .5).sum()); R['q5_eta2_ge_02'] = int((e_all >= .2).sum())
fr = S[S.source.isin(['assemblee', 'senat'])]; en = S[S.source.isin(['uk_commons', 'us_congress'])]
R['q5_eta2_fr_top5'] = [(c, round(float(v), 3)) for c, v in eta2(fr, 'source').sort_values(ascending=False).head(5).items()]
R['q5_eta2_en_top5'] = [(c, round(float(v), 3)) for c, v in eta2(en, 'source').sort_values(ascending=False).head(5).items()]
R['q5_eta2_by_family'] = e_all.groupby(lambda c: FAM.get(c)).median().round(3).to_dict()
fig, ax = plt.subplots(figsize=(10, 3.2))
for fam, c in zip('ABDFGH', ['#3c65c7', '#d6402a', '#8a63a8', '#3a8c74', '#aa782c', '#555']):
    v = e_all[[f for f in FEATS if FAM.get(f) == fam]].sort_values(ascending=False)
    ax.scatter([fam] * len(v), v.values, s=12, color=c, alpha=.7)
ax.set_ylabel('part de variance due à la chambre (êta²)'); ax.set_xlabel('famille de variables')
ax.set_title('Combien chaque variable encode la chambre (échantillon train 120 000 lignes)')
savefig(fig, 'q5_eta2')
del S, X

# ---------------------------------------------------------------- Q6 per parliament x year, with and without short rows
print('Q6', time.time() - T0)
ALL = """(SELECT source, year, n_words, nohit, short5, is_video, procedural, category, theme, lenbin,
          nrc_V_mean, nrc_A_mean, ctx_negative_high_arousal_fraction AS neg FROM tr
          UNION ALL SELECT source, year, n_words, nohit, short5, is_video, procedural, category, theme, lenbin,
          nrc_V_mean, nrc_A_mean, ctx_negative_high_arousal_fraction FROM it)"""
con.execute(f"CREATE TEMP TABLE allr AS SELECT * FROM {ALL} WHERE year BETWEEN 2008 AND 2019")
def ci_frame(where, by):
    return con.execute(f"""SELECT {by}, count(*) n_rows, count(*) FILTER (WHERE NOT nohit) n,
        avg(nrc_V_mean) FILTER (WHERE NOT nohit) v, stddev(nrc_V_mean) FILTER (WHERE NOT nohit) vsd,
        avg(nrc_A_mean) FILTER (WHERE NOT nohit) a, stddev(nrc_A_mean) FILTER (WHERE NOT nohit) asd,
        avg(neg) FILTER (WHERE NOT nohit) g, stddev(neg) FILTER (WHERE NOT nohit) gsd
        FROM allr WHERE {where} GROUP BY ALL ORDER BY ALL""").df().assign(
        vci=lambda d: 1.96 * d.vsd / np.sqrt(d.n), aci=lambda d: 1.96 * d.asd / np.sqrt(d.n), gci=lambda d: 1.96 * d.gsd / np.sqrt(d.n))
yr_all = ci_frame('TRUE', 'source, year'); yr_f = ci_frame('NOT short5', 'source, year')
src_all = ci_frame('TRUE', 'source'); src_f = ci_frame('NOT short5', 'source')
R['q6_source_all'] = src_all.round(5).to_dict('records'); R['q6_source_filtered'] = src_f.round(5).to_dict('records')
R['q6_year_all'] = yr_all.round(5).to_dict('records'); R['q6_year_filtered'] = yr_f.round(5).to_dict('records')
R['q6_short5_share'] = con.execute("SELECT source, avg(short5::INT)*100 FROM allr GROUP BY 1 ORDER BY 1").fetchall()
R['q6_nohit_share'] = con.execute("SELECT source, avg(nohit::INT)*100 FROM allr GROUP BY 1 ORDER BY 1").fetchall()
fig, axs = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, (k, ttl) in zip(axs, [('v', 'valence (nrc_V_mean)'), ('a', 'arousal (nrc_A_mean)'), ('g', 'colère (ctx_negative_high_arousal_fraction)')]):
    for s in SRC:
        for df, ls, lw in [(yr_all, ':', 1), (yr_f, '-', 1.6)]:
            d = df[df.source == s]
            if d.empty: continue
            ax.plot(d.year, d[k], ls=ls, lw=lw, color=COL[s], label=NAME[s] if ls == '-' else None)
            if ls == '-': ax.fill_between(d.year, d[k] - d[k + 'ci'], d[k] + d[k + 'ci'], color=COL[s], alpha=.15, lw=0)
    ax.set_title(ttl, fontsize=9)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=8)
fig.subplots_adjust(bottom=.2)
fig.suptitle('Par chambre et année, 2008-2019. Trait plein : sans lignes de 5 mots ou moins ni vidéos, bande IC 95 %. Pointillé : toutes lignes.', fontsize=8)
fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(F / 'q6_years.png', dpi=130); plt.close(fig)

# ---------------------------------------------------------------- Q7 theme x chamber grid
print('Q7', time.time() - T0)
th = ci_frame("NOT short5 AND theme <> 'none'", 'source, theme')
R['q7_grid'] = th.round(5).to_dict('records')
R['q7_tagged_share'] = con.execute("SELECT source, avg((theme<>'none')::INT)*100 FROM allr WHERE NOT short5 GROUP BY 1 ORDER BY 1").fetchall()
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, (k, ttl) in zip(axs, [('v', 'valence'), ('a', 'arousal'), ('g', 'colère')]):
    piv = th.pivot(index='theme', columns='source', values=k).reindex(index=THEMES, columns=[s for s in SRC if s in set(th.source)])
    dev = piv - piv.mean()
    im = ax.imshow(dev.values, cmap='RdBu_r', aspect='auto', vmin=-np.nanmax(np.abs(dev.values)), vmax=np.nanmax(np.abs(dev.values)))
    ax.grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            big = abs(dev.values[i, j]) > .6 * np.nanmax(np.abs(dev.values))
            ax.text(j, i, f'{piv.values[i, j]:.3f}', ha='center', va='center', fontsize=6.5, color='white' if big else 'black')
    ax.set_xticks(range(piv.shape[1]), [NAME[s] for s in piv.columns], rotation=30, fontsize=7)
    ax.set_yticks(range(len(THEMES)), [TNAME[t] for t in THEMES] if k == 'v' else [''] * 10, fontsize=7)
    ax.set_title(f'{ttl} (couleur : écart à la moyenne de la chambre)', fontsize=8)
savefig(fig, 'q7_grid')

# ---------------------------------------------------------------- Q8 OLS: do chamber gaps survive length + theme + year?
print('Q8', time.time() - T0)
import statsmodels.formula.api as smf
O = con.execute(f"""SELECT source, lenbin, theme, CAST(year AS VARCHAR) yr, nrc_V_mean v, nrc_A_mean a, neg g
    FROM allr WHERE NOT nohit USING SAMPLE 600000 ROWS (reservoir, {SEED})""").df()
R['q8_n'] = len(O)
ref = 'uk_commons'
ols = {}
for y in ('v', 'a', 'g'):
    out = {}
    for spec, f in [('brut', f'{y} ~ C(source, Treatment("{ref}"))'),
                    ('longueur', f'{y} ~ C(source, Treatment("{ref}")) + C(lenbin)'),
                    ('longueur+thème+année', f'{y} ~ C(source, Treatment("{ref}")) + C(lenbin) + C(theme) + C(yr)')]:
        m = smf.ols(f, O).fit(cov_type='HC1')
        out[spec] = {'r2': round(float(m.rsquared), 4),
                     **{k.split('T.')[1].rstrip(']'): (round(float(v), 4), round(float(m.bse[k] * 1.96), 4))
                        for k, v in m.params.items() if 'source' in k}}
    ols[y] = out
R['q8_ols'] = ols
fig, axs = plt.subplots(1, 3, figsize=(12, 3.3))
for ax, (y, ttl) in zip(axs, [('v', 'valence'), ('a', 'arousal'), ('g', 'colère')]):
    others = [s for s in SRC if s != ref and s in O.source.unique()]
    for i, spec in enumerate(['brut', 'longueur', 'longueur+thème+année']):
        vals = [ols[y][spec][s][0] for s in others]; err = [ols[y][spec][s][1] for s in others]
        ax.errorbar(np.arange(len(others)) + (i - 1) * .22, vals, yerr=err, fmt='o', ms=4,
                    color=['#999', '#3c65c7', '#d6402a'][i], label=spec)
    ax.axhline(0, color='k', lw=.8); ax.set_xticks(range(len(others)), [NAME[s] for s in others], rotation=20, fontsize=7)
    ax.set_title(f'{ttl} : écart à la Chambre des communes', fontsize=9)
axs[0].legend(frameon=False, fontsize=7)
savefig(fig, 'q8_ols')

# ---------------------------------------------------------------- Q9 candidates
print('Q9', time.time() - T0)
R['q9_defendu'] = con.execute("""SELECT source, norm_text, count(*) n, avg(ctx_negative_high_arousal_fraction) neg, avg(nrc_V_mean) v
    FROM tr WHERE n_words <= 3 AND NOT nohit GROUP BY ALL HAVING count(*) > 300 ORDER BY neg DESC LIMIT 12""").fetchall()
R['q9_proc_share'] = con.execute("""SELECT source, avg(procedural::INT)*100, avg((category='reaction')::INT)*100,
    sum(CASE WHEN procedural THEN n_words END)*100.0/sum(n_words) FROM allr GROUP BY 1 ORDER BY 1""").fetchall()
R['q9_neg_by_cat'] = con.execute("""SELECT source, category, count(*), avg(neg) FILTER (WHERE NOT nohit), avg(nrc_V_mean) FILTER (WHERE NOT nohit)
    FROM allr GROUP BY ALL ORDER BY ALL""").fetchall()
R['q9_year_slope'] = {}
for s in SRC:
    d = yr_f[yr_f.source == s]
    if len(d) > 3:
        R['q9_year_slope'][s] = {k: round(float(np.polyfit(d.year, d[k], 1)[0] * 10), 5) for k in ('v', 'a', 'g')}
R['q9_theme_rank'] = {s: th[th.source == s].sort_values('g', ascending=False).theme.tolist()[:3] for s in SRC}

# ---------------------------------------------------------------- data_real.js (same shape as web/dist/data.js)
print('JS', time.time() - T0)
js = con.execute("""SELECT source, year::INT AS year, theme AS topic, procedural, CASE WHEN n_words<=10 THEN 'short' ELSE 'long' END AS length,
    count(*)::INT AS n, count(*) FILTER (WHERE NOT nohit)::INT AS measured,
    avg(nrc_V_mean) FILTER (WHERE NOT nohit) valence, avg(nrc_A_mean) FILTER (WHERE NOT nohit) arousal,
    avg(neg) FILTER (WHERE NOT nohit) negative FROM allr WHERE theme <> 'none' GROUP BY ALL ORDER BY ALL""").df()
tot = con.execute("SELECT count(*) FROM allr").fetchone()[0]
rows = []
for r in js.itertuples():
    rows.append({'source': r.source, 'year': int(r.year), 'topic': r.topic, 'procedural': bool(r.procedural), 'length': r.length,
                 'n': int(r.n), 'measured': int(r.measured),
                 **{k: (None if r.measured == 0 or pd.isna(getattr(r, k)) else round(min(1, max(0, float(getattr(r, k)))), 6))
                    for k in ('valence', 'arousal', 'negative')}})
cov = round(js.n.sum() / tot * 100, 1)
R['js_rows'] = len(rows); R['js_coverage'] = cov
prov = (f"{'PROVISIONAL (partial train download; UK and US thin). ' if 'trainb' in TRAIN else ''}Real aggregates, Hi!ckathon 7 train (x_train_final.csv, French, UK, US rows) plus x_Italia.csv, 2008-2019, built by eda-v2/eda_v2.py. "
        f"valence = mean nrc_V_mean, arousal = mean nrc_A_mean, negative = mean ctx_negative_high_arousal_fraction, over rows with at least one NRC hit (measured). "
        f"topic = primary theme from the organisers' keyword dictionary in the chamber's language; rows with no theme ({100 - cov:.1f} % of rows) are not in this file. "
        f"procedural = team detector category chair_procedural, formula_opinion or placeholder. short = 10 words or fewer. Lexical proxies, not the official targets.")
header = f"""/* REAL aggregates (status 'research'), generated by /Users/magloireguillet/Downloads/hackathon/eda-v2/eda_v2.py.
   Same variable (window.BC_DATA) and fields as web/dist/data.js: version, status, period, provenance, rows[{{source, year, topic,
   procedural, length, n, measured, valence, arousal, negative}}].
   Fields kept from the original: version (1), period (2008-2019). Changed: status 'demo' -> 'research', provenance, rows.
   Limits: only theme-tagged rows are included ({cov} % of the {tot:,} rows of 2008-2019), because the site's schema requires one
   of its 10 topics per row; 'short' means 10 words or fewer to match the site label '11+ words'; no official target is used.
   Train file used: {TRAIN} ({R['n']['tr']:,} rows: {', '.join(f'{s} {n:,}' for s, n in R['n_by_source'])}).
   If this is cache/trainb.parquet, x_train_final.csv was not fully downloaded: uk_commons and us_congress strata are thin
   (most cells n < 30). Rerun the pipeline on cache/train.parquet before publishing those two chambers. */
"""
body = "(() => {\n  window.BC_DATA = " + json.dumps({'version': 1, 'status': 'research', 'period': {'start': 2008, 'end': 2019},
                                                   'provenance': prov, 'rows': rows}, ensure_ascii=False) + ";\n})();\n"
assert len(prov) <= 2000
(W / 'data_real.js').write_text(header + body)
json.dump(R, open(W / 'results.json', 'w'), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print('done', time.time() - T0)
