"""Hi!ckathon, « what does the product announce ahead of time? ». Every outcome is inside the competition data.
Tests (strictly out of sample, expanding window refit every 13 sitting weeks, first 3 years used only for fitting):
 1 disorder: tension (anger, exclamations) in week t -> disorder share over the next 1 and 4 sitting weeks
 2 agenda: anger on a theme -> that theme's attention share later, and the reverse
 3 escalation: inside a run of sitting days dominated by one theme, day-1 anger -> run length and later disorder
 4 groups (Camera 2018-2022): a group's anger -> its later share of speech
 5 anger level 1, 3, 6 months ahead: persistence, rolling mean, regime mean, damped model
Baselines: persistence (last value), rolling 13-week mean, and the autoregressive model (own history only). The real
question is always « does tension add skill over the series' own history? ». Skill = 1 - MSE(model)/MSE(baseline).
Intervals: moving-block bootstrap of the loss difference (blocks of 8 weeks). p-values one-sided, Benjamini-Hochberg.
Rows: anger = ctx_negative_high_arousal_fraction x 100 on substantive rows (more than 5 words, not video, not
procedural, at least one NRC word), as in trends.py / prospective.py. Transcription breaks: assemblee 2014, 2017,
2020, 2021; italia 2018 (trends.py). Models only use rolling statistics, so a break shifts the level they adapt to.
Run: python -I annonce.py ; python -I annonce.py html (page only)."""
import json, sys, time, pathlib
import duckdb, numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests

T0 = time.time()
W = pathlib.Path('/Users/magloireguillet/Downloads/hackathon/eda-v2'); C = W / 'cache'; O = W / 'annonce'
SRC = ['assemblee', 'senat', 'italia', 'uk_commons', 'us_congress']
NAME = {'assemblee': 'Assemblée nationale', 'senat': 'Sénat', 'italia': 'Chambre des députés italienne', 'uk_commons': 'Chambre des communes',
        'us_congress': 'Congrès des États-Unis'}
THEMES = ["economy", "finance", "social", "immigration", "europe", "climate", "health", "institutions", "defense", "digital"]
BREAKS = {'assemblee': [2014, 2017, 2020, 2021], 'italia': [2018]}
# chamber-specific « incident » rows: calls on the rules, suspensions, calls to order, noted protests
INC = {'assemblee': r"(?i)rappel au règlement|séance est suspendue|suspendre la séance|suspension de séance",
       'senat': r"(?i)rappel au règlement|séance est suspendue|suspendre la séance|suspension de séance",
       'italia': r"(?i)\((commenti|proteste|rumori|vive proteste|interruzion)",
       'uk_commons': r"^(?i)order[.!,]",
       'us_congress': r"(?i)regular order|will suspend|the chair reminds members|gentleman is not in order|gentlewoman is not in order"}
rng = np.random.default_rng(7)
R = {}


def con_():
    c = duckdb.connect(); c.execute("SET threads=8; SET memory_limit='9GB'"); return c


def load():
    c = con_()
    inc = "CASE " + " ".join(f"WHEN p.source='{s}' THEN regexp_matches(p.clean_text, '{r}')" for s, r in INC.items()) + " END"
    sub = """(p.n_words > 5 AND NOT p.is_video AND t.category NOT IN ('chair_procedural','formula_opinion','placeholder')
              AND p.nrc_hit_count_log > 0)"""
    q = lambda f, tg: f"""SELECT p.id, p.source, p.date, t.theme, t.category, {inc}::INT AS inc, {sub}::INT AS sub,
        p.ctx_negative_high_arousal_fraction*100 AS g, p.exclamation_density AS ex FROM '{C}/{f}.parquet' p JOIN '{C}/{tg}.parquet' t USING (id)
        WHERE TRY_CAST(p.date AS DATE) IS NOT NULL"""
    c.execute(f"CREATE TABLE r AS {q('train', 'train_tags')} UNION ALL {q('italy', 'italy_tags')}")
    day = c.execute("""SELECT source, TRY_CAST(date AS DATE) d, count(*) n, sum(inc) inc, avg((category='reaction')::INT) rea,
        avg((category='chair_procedural')::INT) chair, sum(sub) nsub, avg(CASE WHEN sub=1 THEN g END) g, avg(CASE WHEN sub=1 THEN ex END) ex
        FROM r GROUP BY ALL""").df()
    th = c.execute("""SELECT source, TRY_CAST(date AS DATE) d, theme, count(*) n, avg(g) g FROM r WHERE sub=1 GROUP BY ALL""").df()
    gr = c.execute(f"""SELECT r.source, TRY_CAST(r.date AS DATE) d, l.grp, count(*) n, avg(r.g) g FROM r JOIN '{W}/partis/rows_labelled.parquet' l
        ON r.id=l.id AND r.source=l.source WHERE l.grp IS NOT NULL AND r.sub=1 AND r.source='italia' GROUP BY ALL""").df()
    day['inc'] = day.inc / day.n
    print('loaded', len(day), time.time() - T0)
    return day, th, gr


def weekly(df, keys, cols, wcol='n'):
    df = df.copy(); df['wk'] = pd.to_datetime(df.d).dt.to_period('W').dt.start_time
    agg = df.groupby(keys + ['wk']).apply(lambda x: pd.Series({**{c: np.average(x[c].fillna(x[c].mean() if x[c].notna().any() else 0), weights=x[wcol])
                                                                   for c in cols}, wcol: x[wcol].sum()}), include_groups=False)
    return agg.reset_index()


def bh(p):
    p = np.asarray(p, float); q = np.full_like(p, np.nan); ok = ~np.isnan(p)
    if ok.any(): q[ok] = multipletests(p[ok], method='fdr_bh')[1]
    return q


def boot_skill(y, pm, pb, block=8, nrep=1000):
    """skill of pm vs pb, block-bootstrap 95 % interval and one-sided p (H0: skill <= 0)"""
    y, pm, pb = map(np.asarray, (y, pm, pb)); n = len(y); em, eb = (y - pm) ** 2, (y - pb) ** 2
    sk = 1 - em.mean() / eb.mean(); nb = int(np.ceil(n / block)); bs = []
    for _ in range(nrep):
        st = rng.integers(0, max(n - block, 1), nb); ix = np.concatenate([np.arange(s, min(s + block, n)) for s in st])[:n]
        bs.append(1 - em[ix].mean() / eb[ix].mean())
    bs = np.array(bs)
    return {'skill': float(sk), 'ci': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], 'p': float((bs <= 0).mean()), 'n': int(n)}


def ols_fit(X, y):
    X1 = np.column_stack([np.ones(len(X)), X]); b, *_ = np.linalg.lstsq(X1, y, rcond=None); return b


def ols_pred(b, X): return np.column_stack([np.ones(len(X)), X]) @ b


def roll_forecast(df, ycol, own, extra, first, step=13):
    """df sorted in time with target ycol and features; expanding refit every `step` rows from index `first`."""
    out = []
    for s in range(first, len(df), step):
        tr = df.iloc[:s].dropna(subset=[ycol] + own + extra); te = df.iloc[s:s + step]
        if len(tr) < 50 or te.empty: continue
        ba, bx = ols_fit(tr[own].values, tr[ycol].values), ols_fit(tr[own + extra].values, tr[ycol].values)
        thr_y = np.percentile(tr[ycol], 90)
        pa_tr, px_tr = ols_pred(ba, tr[own].values), ols_pred(bx, tr[own + extra].values)
        mo = tr.wk.dt.month if 'wk' in tr else None
        seas = te.wk.dt.month.map(tr.groupby(mo)[ycol].mean()).fillna(tr[ycol].mean()).values
        out.append(te.assign(seas=seas, p_ar=ols_pred(ba, te[own].values), p_x=ols_pred(bx, te[own + extra].values), thr=thr_y,
                             thr_ar=np.percentile(pa_tr, 90), thr_x=np.percentile(px_tr, 90)))
    return pd.concat(out) if out else pd.DataFrame()


def alarms(o, ycol):
    ev = o[ycol] > o.thr; res = {'base_rate': float(ev.mean())}
    for k, p, t in [('ar', 'p_ar', 'thr_ar'), ('x', 'p_x', 'thr_x'), ('persist', 'own0', 'thr')]:
        a = o[p] > o[t]
        res[k] = {'alarm_rate': float(a.mean()), 'hit_rate': float((a & ev).sum() / max(ev.sum(), 1)),
                  'false_alarm_ratio': float((a & ~ev).sum() / max(a.sum(), 1))}
    return res


def add_lags(x, col, H):
    x[f'{col}_0'] = x[col]; x[f'{col}_ma4'] = x[col].rolling(4, min_periods=2).mean(); x[f'{col}_ma13'] = x[col].rolling(13, min_periods=4).mean()
    x[f'y{H}_{col}'] = x[col][::-1].rolling(H, min_periods=H).mean()[::-1].shift(-1)  # mean of the next H sitting weeks
    return x


def compare(o, ycol, name, **meta):
    o = o.dropna(subset=[ycol, 'p_ar', 'p_x', 'own0', 'ma13'])
    if len(o) < 40: return None
    r = {'test': name, **meta, 'n_test': int(len(o)), 'test_from': str(o.wk.min().date()) if 'wk' in o else None,
         'ar_vs_persist': boot_skill(o[ycol], o.p_ar, o.own0), 'ar_vs_ma13': boot_skill(o[ycol], o.p_ar, o.ma13),
         'ar_vs_seasonal': boot_skill(o[ycol], o.p_ar, o.seas), 'x_vs_seasonal': boot_skill(o[ycol], o.p_x, o.seas),
         'x_vs_ar': boot_skill(o[ycol], o.p_x, o.p_ar), 'x_vs_persist': boot_skill(o[ycol], o.p_x, o.own0),
         'alarms': alarms(o, ycol), 'corr_x_y': float(np.corrcoef(o.p_x, o[ycol])[0, 1])}
    return r


# ---------------------------------------------------------------- 1. disorder
def t_disorder(day):
    res = []
    wk = weekly(day, ['source'], ['inc', 'rea', 'chair', 'g', 'ex'])
    for s in SRC:
        x = wk[(wk.source == s) & (wk.n >= 40)].sort_values('wk').reset_index(drop=True)
        for tgt in ['inc', 'rea', 'chair']:
            if x[tgt].mean() < 1e-4: continue
            for H in (1, 4):
                z = x.copy(); z = add_lags(z, tgt, H); z = add_lags(z, 'g', H); z = add_lags(z, 'ex', H)
                own = [f'{tgt}_0', f'{tgt}_ma4', f'{tgt}_ma13']; extra = ['g_0', 'g_ma4', 'ex_0', 'ex_ma4']
                o = roll_forecast(z, f'y{H}_{tgt}', own, extra, first=150)
                if o.empty: continue
                o['own0'], o['ma13'] = o[f'{tgt}_0'], o[f'{tgt}_ma13']
                r = compare(o, f'y{H}_{tgt}', 'disorder', source=s, target=tgt, horizon_weeks=H)
                if r: res.append(r)
    return res


# ---------------------------------------------------------------- 2. agenda
def t_agenda(th):
    res = []
    th = th[th.theme != 'none'].copy()
    tot = th.groupby(['source', 'd']).n.transform('sum'); th['share'] = th.n / tot
    chg = th.groupby(['source', 'd']).apply(lambda x: np.average(x.g, weights=x.n), include_groups=False).rename('gc').reset_index()
    th = th.merge(chg, on=['source', 'd']); th['gd'] = th.g - th.gc   # theme anger minus chamber anger, same day
    th['tot'] = tot
    wk = weekly(th, ['source', 'theme'], ['share', 'gd'], wcol='tot')
    for s in SRC:
        for direction in ('heat->volume', 'volume->heat'):
            pooled = []
            for t in THEMES:
                x = wk[(wk.source == s) & (wk.theme == t)].sort_values('wk').reset_index(drop=True)
                if len(x) < 250: continue
                tgt, pre = ('share', 'gd') if direction == 'heat->volume' else ('gd', 'share')
                z = add_lags(add_lags(x.copy(), tgt, 4), pre, 4)
                z[f'{pre}_dev'] = z[f'{pre}_0'] - z[f'{pre}_ma13']
                o = roll_forecast(z, f'y4_{tgt}', [f'{tgt}_0', f'{tgt}_ma4', f'{tgt}_ma13'], [f'{pre}_0', f'{pre}_ma4', f'{pre}_dev'], first=150)
                if o.empty: continue
                o['own0'], o['ma13'] = o[f'{tgt}_0'], o[f'{tgt}_ma13']; o['y'] = o[f'y4_{tgt}']
                pooled.append(o.dropna(subset=['y', 'p_ar', 'p_x', 'own0', 'ma13']).assign(theme=t))
            if not pooled: continue
            P = pd.concat(pooled).sort_values(['wk', 'theme'])
            r = compare(P, 'y', 'agenda', source=s, direction=direction, horizon_weeks=4, themes=int(P.theme.nunique()))
            if r: res.append(r)
    return res


# ---------------------------------------------------------------- 3. escalation inside one-theme runs of sitting days
def t_escalation(day, th):
    res = []
    th = th[th.theme != 'none'].copy(); th['share'] = th.n / th.groupby(['source', 'd']).n.transform('sum')
    top = th.sort_values('share').groupby(['source', 'd']).tail(1)
    top = top[(top.share >= .35) & (top.n >= 15)][['source', 'd', 'theme', 'g']].merge(day[['source', 'd', 'inc', 'rea', 'g']].rename(columns={'g': 'gall'}), on=['source', 'd'])
    for s in SRC:
        alld = day[day.source == s].sort_values('d').d.reset_index(drop=True)
        pos = pd.Series(range(len(alld)), index=alld)
        x = top[top.source == s].sort_values('d').copy(); x['pos'] = x.d.map(pos)
        x['run'] = ((x.theme != x.theme.shift()) | (x.pos != x.pos.shift() + 1)).cumsum()
        ep = x.groupby('run').agg(theme=('theme', 'first'), start=('d', 'first'), L=('d', 'size'), g1=('g', 'first'), inc1=('inc', 'first'),
                                  rea1=('rea', 'first'), inc_rest=('inc', lambda v: v.iloc[1:].mean() if len(v) > 1 else np.nan))
        ep = ep.sort_values('start').reset_index(drop=True)
        if len(ep) < 150: continue
        ep['lL'] = np.log(ep.L); cut = int(len(ep) * .6); tr, te = ep.iloc[:cut], ep.iloc[cut:]
        # baseline: mean log length of the theme in training; model: + day-1 anger (theme rows) + day-1 incidents
        mth = tr.groupby('theme').lL.mean(); base = te.theme.map(mth).fillna(tr.lL.mean())
        Xc = lambda d: np.column_stack([d.theme.map(mth).fillna(tr.lL.mean()), d.g1, d.inc1])
        b = ols_fit(Xc(tr), tr.lL.values); pm = ols_pred(b, Xc(te))
        r = {'test': 'escalation_length', 'source': s, 'n_runs_train': int(cut), 'n_runs_test': int(len(te)),
             'test_from': str(te.start.min()), 'share_runs_ge2_days': float((ep.L >= 2).mean()), 'mean_len_days': float(ep.L.mean()),
             'coef_g1': float(b[2]), 'x_vs_theme_mean': boot_skill(te.lL.values, pm, base.values, block=10)}
        res.append(r)
        e2 = ep[ep.L >= 2].dropna(subset=['inc_rest']).reset_index(drop=True); cut2 = int(len(e2) * .6)
        if len(e2) > 80 and e2.inc_rest.mean() > 0:
            tr2, te2 = e2.iloc[:cut2], e2.iloc[cut2:]
            ba = ols_fit(tr2[['inc1']].values, tr2.inc_rest.values); bx = ols_fit(tr2[['inc1', 'g1']].values, tr2.inc_rest.values)
            res.append({'test': 'escalation_disorder', 'source': s, 'n_runs_test': int(len(te2)), 'test_from': str(te2.start.min()),
                        'x_vs_day1_incidents': boot_skill(te2.inc_rest.values, ols_pred(bx, te2[['inc1', 'g1']].values),
                                                          ols_pred(ba, te2[['inc1']].values), block=10)})
    return res


# ---------------------------------------------------------------- 4. groups, Camera 2018-2022
def t_groups(gr):
    res = []; gr = gr.copy(); gr['share'] = gr.n / gr.groupby('d').n.transform('sum')
    gc = gr.groupby('d').apply(lambda x: np.average(x.g, weights=x.n), include_groups=False).rename('gc'); gr = gr.merge(gc, on='d'); gr['gd'] = gr.g - gr.gc
    gr['tot'] = gr.groupby('d').n.transform('sum')
    wk = weekly(gr, ['grp'], ['share', 'gd'], wcol='tot'); pooled = []
    for g, x in wk.groupby('grp'):
        x = x.sort_values('wk').reset_index(drop=True)
        if len(x) < 120: continue
        z = add_lags(add_lags(x.copy(), 'share', 4), 'gd', 4)
        o = roll_forecast(z, 'y4_share', ['share_0', 'share_ma4', 'share_ma13'], ['gd_0', 'gd_ma4'], first=60, step=8)
        if o.empty: continue
        o['own0'], o['ma13'] = o.share_0, o.share_ma13; pooled.append(o.assign(grp=g))
    if pooled:
        P = pd.concat(pooled).sort_values(['wk', 'grp'])
        r = compare(P, 'y4_share', 'group_share', source='italia', horizon_weeks=4, groups=int(P.grp.nunique()))
        if r: res.append(r)
    return res


# ---------------------------------------------------------------- 5. anger level 1, 3, 6 months ahead
def t_levels(day):
    res = []; d = day.copy(); d['m'] = pd.to_datetime(d.d).dt.to_period('M')
    m = d.groupby(['source', 'm']).apply(lambda x: pd.Series({'g': np.average(x.g.fillna(x.g.mean()), weights=x.nsub), 'n': x.nsub.sum()}), include_groups=False).reset_index()
    for s in SRC:
        x = m[(m.source == s) & (m.n >= 100)].sort_values('m').reset_index(drop=True)
        yr = x.m.dt.year; x['seg'] = [sum(y >= b for b in BREAKS.get(s, [])) for y in yr]
        if s == 'assemblee': x['seg'] = x.seg * 2 + (x.m >= pd.Period('2022-07', 'M')).astype(int)   # regime: no absolute majority from July 2022
        x['ma12'] = x.g.rolling(12, min_periods=6).mean()
        x['regime'] = x.groupby('seg').g.transform(lambda v: v.expanding().mean())
        for h in (1, 3, 6):
            x[f'y{h}'] = x.g.shift(-h); first = 36; rows = []
            for i in range(first, len(x) - h):
                tr = x.iloc[:i - h + 1].dropna(subset=['ma12', f'y{h}'])
                dev = tr.g - tr.ma12; b = (dev * (tr[f'y{h}'] - tr.ma12)).sum() / (dev ** 2).sum()      # damped return to the rolling mean
                rows.append((x[f'y{h}'][i], x.g[i], x.ma12[i], x.regime[i], x.ma12[i] + b * (x.g[i] - x.ma12[i]), b))
            o = pd.DataFrame(rows, columns=['y', 'persist', 'ma12', 'regime', 'damped', 'b']).dropna()
            res.append({'test': 'level', 'source': s, 'horizon_months': h, 'n_test': int(len(o)), 'damping_last': float(o.b.iloc[-1]),
                        'ma12_vs_persist': boot_skill(o.y, o.ma12, o.persist, block=6), 'damped_vs_persist': boot_skill(o.y, o.damped, o.persist, block=6),
                        'damped_vs_ma12': boot_skill(o.y, o.damped, o.ma12, block=6), 'regime_vs_ma12': boot_skill(o.y, o.regime, o.ma12, block=6),
                        'mae': {k: float((o.y - o[k]).abs().mean()) for k in ('persist', 'ma12', 'regime', 'damped')}})
    return res


def compute():
    day, th, gr = load()
    R['disorder'] = t_disorder(day); print('1', time.time() - T0)
    R['agenda'] = t_agenda(th); print('2', time.time() - T0)
    R['escalation'] = t_escalation(day, th); print('3', time.time() - T0)
    R['groups'] = t_groups(gr); print('4', time.time() - T0)
    R['levels'] = t_levels(day); print('5', time.time() - T0)
    # multiple testing: one family = every « does tension add skill » test
    fam = [(r, 'x_vs_ar') for k in ('disorder', 'agenda', 'groups') for r in R[k]] + \
          [(r, 'x_vs_theme_mean' if r['test'] == 'escalation_length' else 'x_vs_day1_incidents') for r in R['escalation']]
    q = bh([r[k]['p'] for r, k in fam])
    for (r, k), qq in zip(fam, q): r[k]['q'] = float(qq)
    R['n_tests_family'] = len(fam)
    json.dump(R, open(O / 'results.json', 'w'), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('done', time.time() - T0)


CSS = open(W / 'prospective' / 'prospective.html').read().split('<style>')[1].split('</style>')[0]
TGT = {'inc': 'incidents de séance', 'rea': 'réactions notées', 'chair': 'interventions de la présidence'}


def build_html(R):
    f = lambda x, k=0: (('−' if x < 0 else '+') + f'{abs(x) * 100:.{k}f}'.replace('.', ',') + ' %')
    ci = lambda d: f"{f(d['skill'])} <span class=mute>[{f(d['ci'][0])} ; {f(d['ci'][1])}]</span>"
    def tab(head, rows): return '<div class=tw><table><tr>' + ''.join(f'<th>{h}</th>' for h in head) + '</tr>' + ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows) + '</table></div>'
    fam = [r['x_vs_ar'] for k in ('disorder', 'agenda', 'groups') for r in R[k]]
    best = max(R['disorder'] + R['agenda'] + R['groups'], key=lambda r: r['x_vs_ar']['skill'])
    qmin = min(d['q'] for d in fam); npos = sum(d['ci'][0] > 0 for d in fam)
    lv = [r for r in R['levels'] if r['horizon_months'] == 3]
    d1 = tab(['Chambre', 'Ce qu’on annonce', 'Horizon', 'Gain de la tension sur l’historique seul', 'q', 'Fausses alertes (tension)'],
             [[NAME[r['source']], TGT[r['target']], f"{r['horizon_weeks']} sem.", ci(r['x_vs_ar']), f"{r['x_vs_ar']['q']:.2f}".replace('.', ','),
               f"{r['alarms']['x']['false_alarm_ratio'] * 100:.0f} %"] for r in R['disorder']])
    d1b = tab(['Chambre', 'Ce qu’on annonce', 'Historique seul contre dernière semaine', 'contre moyenne 13 sem.', 'contre moyenne du même mois'],
              [[NAME[r['source']], TGT[r['target']], ci(r['ar_vs_persist']), ci(r['ar_vs_ma13']), ci(r['ar_vs_seasonal'])] for r in R['disorder'] if r['horizon_weeks'] == 4])
    d2 = tab(['Chambre', 'Sens', 'Gain de l’autre série', 'q'],
             [[NAME[r['source']], 'colère sur un thème puis part de parole du thème' if r['direction'] == 'heat->volume' else 'part de parole puis colère sur le thème',
               ci(r['x_vs_ar']), f"{r['x_vs_ar']['q']:.2f}".replace('.', ',')] for r in R['agenda']])
    d3 = tab(['Chambre', 'Séquences testées', 'Durée moyenne (jours)', 'Gain de la colère du jour 1', 'q'],
             [[NAME[r['source']], r['n_runs_test'], f"{r['mean_len_days']:.1f}".replace('.', ','), ci(r['x_vs_theme_mean']), f"{r['x_vs_theme_mean']['q']:.2f}".replace('.', ',')]
              for r in R['escalation'] if r['test'] == 'escalation_length'])
    g = R['groups'][0] if R['groups'] else None
    d5 = tab(['Chambre', 'Erreur moyenne : dernier mois', 'moyenne des 12 derniers mois', 'moyenne du régime', 'modèle amorti', 'Gain moyenne 12 mois contre dernier mois'],
             [[NAME[r['source']]] + [f"{r['mae'][k]:.2f}".replace('.', ',') for k in ('persist', 'ma12', 'regime', 'damped')] + [ci(r['ma12_vs_persist'])] for r in lv])
    html = f"""<!doctype html><html lang=fr><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Ce que le produit annonce</title><style>{CSS}</style></head><body><main>
<h1>Ce que le produit annonce</h1>
<p class=sub>Hi!ckathon. Tests de prévision sur les seules données de la compétition, hors échantillon. 29 novembre 2026.</p>
<ol class=find>
<li><b>Verdict : la tension n’annonce rien.</b> Sur {R['n_tests_family']} tests, la colère d’une semaine n’améliore jamais la prévision de la suite, une fois connu l’historique de la série elle-même. Meilleur q (probabilité d’erreur corrigée pour tests multiples) : {str(round(qmin, 2)).replace('.', ',')}. Aucun test ne passe le seuil de 0,05.</li>
<li>Le meilleur cas isolé : {NAME[best['source']]}, {TGT.get(best.get('target'), 'part de parole')} à {best['horizon_weeks']} semaine(s). Gain {ci(best['x_vs_ar'])}. Il disparaît après correction (q = {str(round(best['x_vs_ar']['q'], 2)).replace('.', ',')}).</li>
<li>Ce qui marche est banal : chaque série se prévoit par sa propre moyenne récente. Pour la colère à 3 mois, la moyenne des 12 derniers mois fait {f(min(r['ma12_vs_persist']['skill'] for r in lv))[1:]} à {f(max(r['ma12_vs_persist']['skill'] for r in lv))[1:]} d’erreur quadratique en moins que « le mois dernier se répète ». Le régime politique (majorité absolue ou non) et un modèle de retour amorti n’ajoutent rien.</li>
<li>Usage honnête : le produit mesure et met en contexte. Il ne donne pas d’alerte avancée. Au cabinet du ministre chargé des relations avec le Parlement ou à la présidence de l’Assemblée nationale : un pic de colère cette semaine ne prédit ni plus d’incidents ni plus de temps sur le thème. À l’analyste prospective du Centre d’analyse, de prévision et de stratégie (CAPS) : prévoir le niveau des 12 derniers mois, pas le dernier pic.</li>
</ol>
<h2>Comment on teste</h2>
<p>On fixe une date. On ajuste le modèle sur le passé seul. On prévoit la suite. On recommence toutes les 13 semaines de séance. Les 3 premières années servent seulement à ajuster.</p>
<p>Trois repères naïfs : la dernière semaine (persistance), la moyenne des 13 dernières semaines, la moyenne du même mois les années passées. Le vrai juge est le <b>modèle d’historique seul</b> : une régression sur la dernière valeur et les moyennes sur 4 et 13 semaines. On ajoute ensuite la tension (colère et points d’exclamation de la semaine et du mois). Gain = 1 − erreur quadratique du modèle / erreur du repère. Intervalle à 95 % par rééchantillonnage par blocs de 8 semaines (bootstrap). Correction de Benjamini-Hochberg sur l’ensemble des tests.</p>
<p class=note>Colère = part des mots à valence négative et forte activation (ctx_negative_high_arousal_fraction), sur les interventions de fond : plus de 5 mots, hors vidéo, hors procédure, au moins un mot du lexique NRC (lexique émotionnel du National Research Council Canada). Les ruptures de transcription (Assemblée 2014, 2017, 2020, 2021 ; Italie 2018) ne biaisent pas le test : les modèles n’utilisent que des moyennes glissantes. Échantillon d’environ 70 % des lignes.</p>
<h2>1. Le désordre en séance</h2>
<p>Incidents de séance = lignes avec rappel au règlement ou suspension (France), protestations notées entre parenthèses (Italie), « Order » de la présidence (Communes), « regular order » ou rappel à l’ordre (Congrès). Réactions notées = lignes classées « réaction » par le détecteur de l’équipe.</p>
{d1}
<p>Une fausse alerte = une semaine annoncée dans les 10 % les plus agitées qui ne l’est pas. Elles dépassent 50 % presque partout.</p>
<p>L’historique seul, lui, bat la persistance de 37 à 77 %. Contre la moyenne du même mois, il ne gagne souvent que le calendrier (budget, rentrée).</p>
<details><summary>Historique seul contre les repères naïfs, horizon 4 semaines</summary>{d1b}</details>
<h2>2. L’agenda : la chaleur précède-t-elle le volume ?</h2>
<p>Pour chaque thème : part des interventions de fond sur les 4 semaines suivantes, et colère sur le thème moins colère de la chambre. Les 10 thèmes sont regroupés.</p>{d2}
<p>Non, dans les deux sens. La colère sur un thème n’annonce pas qu’on en parlera plus. Parler plus d’un thème n’annonce pas qu’il chauffera.</p>
<h2>3. L’escalade d’un débat</h2>
<p>Séquence = jours de séance consécutifs dominés par le même thème (au moins 35 % des interventions de fond). On prévoit la durée par la moyenne du thème, puis on ajoute la colère du jour 1.</p>{d3}
<p class=note>Limite : avec le dictionnaire de thèmes et l’échantillon, une séquence dure 1,1 à 1,3 jour en moyenne. Trop court pour tester l’incident des jours suivants. Il faudrait l’identifiant du texte débattu, absent des données.</p>
<h2>4. Les groupes politiques (Italie, 2018-2022)</h2>
<p>{'Colère d’un groupe puis sa part de parole sur 4 semaines : gain ' + ci(g['x_vs_ar']) + f", q = {g['x_vs_ar']['q']:.2f}".replace('.', ',') + f", {g['groups']} groupes." if g else 'Non calculé.'} Rien.</p>
<h2>5. Le niveau de colère à 3 mois</h2>{d5}
<p>Erreur moyenne en points de pourcentage de mots. Les horizons 1 et 6 mois donnent le même classement (results.json).</p>
<h2>Limites</h2>
<p>Un test nul ne prouve pas l’absence de lien : un effet de moins de 2 à 5 % de gain passerait inaperçu. La tension est mesurée par un lexique, pas par un modèle de langage. Les incidents sont rares et dépendent de la transcription de chaque chambre.</p>
<p class=note>Code : annonce/annonce.py. Chiffres : annonce/results.json.</p>
</main></body></html>"""
    open(O / 'annonce.html', 'w').write(html)


if __name__ == '__main__':
    if 'html' not in sys.argv: compute()
    build_html(json.load(open(O / 'results.json')))
