"""Decision backtests: what would the parliamentary tension indicator have shown, and when, on six real cases?
Signal = competition data only (cache/train.parquet, cache/italy.parquet, their *_tags.parquet, and partis/rows_labelled.parquet
which holds group labels read from the speech text itself). External dates (cases.csv) are reference points only, never inputs.
Rows: substantive rule of trends.py (> 5 words, not video, not procedural, >= 1 NRC word).
Per chamber x week: attention = share of substantive rows matching the case keywords; tension = mean anger proxy
(ctx_negative_high_arousal_fraction) of matching rows, plus valence and arousal.
Shocks: attention z = binomial z of this week's keyword count vs the trailing 26 sitting weeks' rate;
tension z = (mean anger of case rows - mean anger of the case's theme rows over the trailing 52 weeks) / (sd / sqrt(n)).
Alert: attention z >= 3 with >= 3 rows, or tension z >= 2 with >= 5 rows. Alert is readable at the end of its week (Sunday).
False alarms: alert weeks of the same keyword set outside every case window, per year of sittings.
Run: .venv/bin/python -I decisions.py  -> results.json, decisions.html"""
import base64, csv, io, json, pathlib, re
import duckdb, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

W = pathlib.Path('/Users/magloireguillet/Downloads/hackathon/eda-v2'); C = W / 'cache'; O = W / 'decisions'
NAME = {'assemblee': 'Assemblée nationale', 'senat': 'Sénat', 'italia': 'Camera dei deputati', 'uk_commons': 'Chambre des communes'}
COL = {'assemblee': '#3c65c7', 'senat': '#8a63a8', 'italia': '#3a8c74', 'uk_commons': '#aa782c'}
MIN_WEEK = 20; ATT_Z = 3.0; ATT_N = 3; TEN_Z = 2.0; TEN_N = 5; TRAIL_ATT = 26; TRAIL_TEN = 52

CASES = [
 dict(id='superprofits', titre='TotalEnergies et la taxe sur les superprofits', qui='directeur des affaires publiques',
      kw=r"super[- ]?profits?|surprofits?|superdividendes?|taxe exceptionnelle|contribution exceptionnelle|contribution temporaire de solidarit|windfall",
      ep=[('assemblee', '2022-05-01', '2024-06-07'), ('senat', '2022-05-01', '2026-06-30')]),
 dict(id='pfas', titre="L'Oréal, cosmétiques et PFAS", qui='directeur des affaires publiques',
      kw=r"pfas|polluants? éternels?|perfluor|polyfluoroalkyl",
      ep=[('assemblee', '2023-06-01', '2024-06-07'), ('senat', '2023-06-01', '2025-06-30')]),
 dict(id='perturbateurs', titre="Cosmétiques et perturbateurs endocriniens", qui='directeur des affaires publiques',
      kw=r"perturbateurs? endocriniens?",
      ep=[('assemblee', '2015-01-01', '2024-06-07'), ('senat', '2015-01-01', '2026-06-30')]),
 dict(id='neonics', titre='Pesticides : néonicotinoïdes et loi Duplomb', qui='directeur des affaires publiques (agrochimie, sucre)',
      kw=r"néonicotino|neonicotino|acétamipride|acetamipride|duplomb",
      ep=[('assemblee', '2015-09-01', '2016-09-30'), ('senat', '2015-09-01', '2016-09-30'),
          ('assemblee', '2020-06-01', '2021-01-31'), ('senat', '2020-06-01', '2021-01-31'),
          ('senat', '2024-10-01', '2025-09-30')]),
 dict(id='retraites', titre='Réforme des retraites 2023', qui='gouvernement',
      kw=r"retraites?|64 ans|âge légal|age légal",
      ep=[('assemblee', '2022-09-01', '2023-06-30'), ('senat', '2022-09-01', '2023-06-30')]),
 dict(id='italie2018', titre="Italie 2018 : budget contre Commission européenne", qui='investisseur (dette italienne)',
      kw=r"manovra|deficit|disavanzo|spread|legge di bilancio|documento programmatico|nota di aggiornamento|commissione europea|bruxelles",
      ep=[('italia', '2018-03-01', '2019-03-31')]),
 dict(id='brexit', titre='Brexit : votes significatifs (meaningful votes) 2019', qui='investisseur ou gouvernement',
      kw=r"meaningful vote|withdrawal agreement|backstop|no[- ]deal|brexit|article 50",
      ep=[('uk_commons', '2018-09-01', '2019-07-31')]),
]

con = duckdb.connect(); con.execute("SET threads=8; SET memory_limit='9GB'")
con.execute(f"""CREATE TABLE sub AS SELECT p.id, p.source, try_strptime(p.date, '%Y-%m-%d')::DATE AS d, lower(p.clean_text) AS lt,
    p.ctx_negative_high_arousal_fraction AS g, p.nrc_V_mean AS v, p.nrc_A_mean AS a, t.theme, l.grp
  FROM (SELECT * FROM '{C}/train.parquet' UNION ALL BY NAME SELECT * FROM '{C}/italy.parquet') p
  JOIN (SELECT * FROM '{C}/train_tags.parquet' UNION ALL SELECT * FROM '{C}/italy_tags.parquet') t USING (id)
  LEFT JOIN '{W}/partis/rows_labelled.parquet' l USING (id)
  WHERE p.n_words > 5 AND NOT p.is_video AND t.category NOT IN ('chair_procedural','formula_opinion','placeholder')
    AND p.nrc_hit_count_log > 0 AND p.year >= 2010 AND p.source IN ('assemblee','senat','italia','uk_commons')""")
con.execute("DELETE FROM sub WHERE d IS NULL")
con.execute("ALTER TABLE sub ADD COLUMN w DATE; UPDATE sub SET w = date_trunc('week', d)")
ALLW = con.execute("SELECT source, w, count(*) n FROM sub GROUP BY ALL").df()
THW = con.execute("SELECT source, theme, w, count(*) n, sum(g) sg, sum(g*g) sgg FROM sub GROUP BY ALL").df()
DP = list(csv.DictReader(open(O / 'cases.csv', encoding='utf-8')))


def weekly(case, src):
    kw = case['kw'].replace("'", "''")
    k = con.execute(f"""SELECT w, count(*) nk, avg(g) g, avg(v) v, avg(a) a, mode(theme) FILTER (WHERE theme <> 'none') th
        FROM sub WHERE source = '{src}' AND regexp_matches(lt, '{kw}') GROUP BY w""").df()
    base = ALLW[(ALLW.source == src) & (ALLW.n >= MIN_WEEK)][['w', 'n']].sort_values('w')
    df = base.merge(k, on='w', how='left').fillna({'nk': 0}).sort_values('w').reset_index(drop=True)
    df['w'] = pd.to_datetime(df.w)
    th = con.execute(f"""SELECT mode(theme) FROM sub WHERE source = '{src}' AND theme <> 'none' AND regexp_matches(lt, '{kw}')""").fetchone()[0]
    # attention z: binomial vs trailing 26 sitting weeks
    tk = df.nk.shift(1).rolling(TRAIL_ATT, min_periods=8).sum(); tn = df.n.shift(1).rolling(TRAIL_ATT, min_periods=8).sum()
    p0 = np.maximum(tk, .5) / tn
    df['att'] = df.nk / df.n; df['att0'] = p0
    df['z_att'] = (df.nk - df.n * p0) / np.sqrt(df.n * p0 * (1 - p0))
    # tension z vs the case theme's own trailing 52 weeks
    t = THW[(THW.source == src) & (THW.theme == th)][['w', 'n', 'sg', 'sgg']].copy(); t['w'] = pd.to_datetime(t.w)
    t = df[['w']].merge(t, on='w', how='left').fillna(0)
    rn = t.n.shift(1).rolling(TRAIL_TEN, min_periods=10).sum(); rs = t.sg.shift(1).rolling(TRAIL_TEN, min_periods=10).sum()
    rss = t.sgg.shift(1).rolling(TRAIL_TEN, min_periods=10).sum()
    mu = rs / rn; sd = np.sqrt(np.maximum(rss / rn - mu ** 2, 1e-12))
    df['g0'] = mu.values; df['z_ten'] = np.where(df.nk >= TEN_N, (df.g - mu.values) / (sd.values / np.sqrt(df.nk.clip(lower=1))), np.nan)
    df['a_att'] = (df.z_att >= ATT_Z) & (df.nk >= ATT_N)
    df['a_ten'] = (df.z_ten >= TEN_Z)
    df['alert'] = df.a_att | df.a_ten
    return df, th


def png(fig):
    b = io.BytesIO(); fig.savefig(b, format='png', dpi=110, bbox_inches='tight'); plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()


def say(r, src, th):
    parts = [f"semaine du {r.w:%d/%m/%Y}, {NAME[src]} : {int(r.nk)} interventions sur le sujet, soit {r.att * 100:.1f} % "
             f"des interventions substantielles (habituellement {r.att0 * 100:.2f} %)"]
    if r.a_ten:
        parts.append(f"colère {r.g * 100:.1f} % des mots contre {r.g0 * 100:.1f} % pour le thème « {th} » (z = {r.z_ten:.1f})")
    elif not np.isnan(r.z_ten):
        parts.append(f"ton {'plus' if r.z_ten > 0 else 'moins'} tendu que le thème « {th} » mais sans choc (z = {r.z_ten:.1f})")
    return re.sub(r'(\d)\.(\d)', r'\1,\2', ' ; '.join(parts)) + '.'


R = {'regle': 'Signal calculé uniquement sur les données du concours ; sources externes = repères de comparaison seulement.',
     'params': dict(min_rows_week=MIN_WEEK, att_z=ATT_Z, att_n=ATT_N, ten_z=TEN_Z, ten_n=TEN_N, trail_att=TRAIL_ATT, trail_ten=TRAIL_TEN),
     'cases': {}}
for case in CASES:
    out = {'titre': case['titre'], 'decideur': case['qui'], 'keywords': case['kw'], 'episodes': []}
    pts = [p for p in DP if p['case'] == case['id']]
    for src, a, b in case['ep']:
        df, th = weekly(case, src)
        win = df[(df.w >= a) & (df.w <= b)]
        # false alarms outside all windows of this case and this chamber
        mask = pd.Series(True, index=df.index)
        for s2, a2, b2 in case['ep']:
            if s2 == src: mask &= ~((df.w >= pd.Timestamp(a2) - pd.Timedelta(weeks=8)) & (df.w <= b2))
        outside = df[mask & (df.w >= df.w.min() + pd.Timedelta(weeks=52))]
        fa = int(outside.alert.sum()); yrs = len(outside) / 36  # about 36 sitting weeks a year
        ep = {'chambre': src, 'debut': a, 'fin': b, 'theme_reference': th, 'n_rows_case': int(win.nk.sum()),
              'n_weeks': int(len(win)), 'false_alarms_outside': fa, 'false_alarms_per_year': round(fa / yrs, 2) if yrs else None,
              'alerts': []}
        for _, r in win[win.alert].iterrows():
            ep['alerts'].append({'semaine': f"{r.w:%Y-%m-%d}", 'lisible_le': f"{r.w + pd.Timedelta(days=6):%Y-%m-%d}",
                                 'n': int(r.nk), 'att_pct': round(r.att * 100, 2), 'z_att': round(float(r.z_att), 1),
                                 'z_ten': None if np.isnan(r.z_ten) else round(float(r.z_ten), 1),
                                 'type': '+'.join(x for x, f in (('attention', r.a_att), ('tension', r.a_ten)) if f),
                                 'texte': say(r, src, th)})
        # groups stated in the text (Italy prefix, France self-declaration)
        kw = case['kw'].replace("'", "''")
        grp = con.execute(f"""SELECT grp, count(*) n, avg(g) g FROM sub WHERE source = '{src}' AND d BETWEEN '{a}' AND '{b}'
            AND regexp_matches(lt, '{kw}') AND grp IS NOT NULL GROUP BY 1 ORDER BY 2 DESC""").df()
        ep['groupes'] = [{'groupe': x.grp, 'n': int(x.n), 'colere_pct': round(x.g * 100, 2)} for x in grp.itertuples()]
        ep['series'] = [{'w': f"{r.w:%Y-%m-%d}", 'n': int(r.n), 'nk': int(r.nk), 'att': round(r.att, 5),
                         'z_att': None if pd.isna(r.z_att) else round(float(r.z_att), 2),
                         'g': None if pd.isna(r.g) else round(float(r.g), 5),
                         'z_ten': None if pd.isna(r.z_ten) else round(float(r.z_ten), 2)} for _, r in win.iterrows()]
        # chart
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 3.6), sharex=True, gridspec_kw={'height_ratios': [1.3, 1]})
        a1.bar(win.w, win.att * 100, width=5, color=COL[src]); a1.set_ylabel('attention, %', fontsize=8)
        a2.plot(win.w, win.z_ten, 'o-', ms=3, lw=1, color='#444'); a2.axhline(TEN_Z, color='#c33', lw=.7, ls=':')
        a2.axhline(0, color='#999', lw=.5); a2.set_ylabel('tension, z', fontsize=8)
        for x in win[win.alert].w:
            for ax in (a1, a2): ax.axvline(x, color='#e08a00', lw=1.6, alpha=.55)
        shown = [p for p in pts if pd.Timestamp(a) <= pd.Timestamp(p['date']) <= pd.Timestamp(b) and p['chambre'] in (src, 'all', '')]
        for i, p in enumerate(sorted(shown, key=lambda p: p['date'])):
            dt = pd.Timestamp(p['date'])
            for ax in (a1, a2): ax.axvline(dt, color='k', lw=.8, ls='--')
            a1.text(dt, a1.get_ylim()[1] * (.98 - .2 * (i % 4)), p['code'], fontsize=7, va='top', ha='left',
                    bbox=dict(fc='white', ec='none', pad=.5))
        for ax in (a1, a2):
            ax.spines[['top', 'right']].set_visible(False); ax.tick_params(labelsize=7); ax.grid(alpha=.2)
        a2.xaxis.set_major_formatter(mdates.DateFormatter('%m/%y'))
        ep['png'] = png(fig)
        out['episodes'].append(ep)
    R['cases'][case['id']] = out

# Verdicts written after reading the alerts above against cases.csv (alert date = Sunday of the alert week).
VERDICTS = {
 '_answer': "Sur six cas réels, l'indicateur n'aurait devancé ni la presse ni une décision : l'attention suit l'ordre du jour, "
            "public plusieurs semaines avant, et la tension n'a franchi son seuil qu'au moment de la décision ou après ; "
            "il n'aurait changé aucune des décisions testées.",
 'superprofits': {'verdict': 'plus tard, puis même moment', 'resume':
    "Première alerte lisible le 24/07/2022 à l'Assemblée, après Bruno Le Maire dans la presse (21/07), la remise de TotalEnergies (22/07) "
    "et le rejet des amendements (23/07). Seconde alerte, attention et tension, lisible le 16/10/2022, trois jours avant le 49.3 (19/10).",
    'detail': "L'alerte d'octobre 2022 est la plus utile de l'étude. Les interventions citent Total et Exxon, les grèves des raffineries et "
    "« si vous aviez accepté de taxer les superprofits ». Mais ces grèves étaient déjà en une de la presse. Pour un directeur des affaires "
    "publiques de TotalEnergies, l'entreprise avait déjà agi le 22/07 avec sa remise. Le signal n'aurait pas avancé son calendrier. "
    "Il ne dit pas non plus quels groupes travailler : en France, le texte nomme le groupe dans une seule intervention du cas. "
    "Au Sénat, les alertes tombent les semaines de débat budgétaire (01/08/2022, 18/11/2024), que l'ordre du jour annonçait. "
    "Rien en novembre 2025 sur la suppression de la contribution : seulement 2 interventions du cas en 2025 dans l'échantillon."},
 'pfas': {'verdict': 'même moment', 'resume':
    "Alerte lisible le 31/03/2024, semaine de la commission, quatre jours avant le vote de l'Assemblée (04/04/2024) et trois jours avant "
    "le rassemblement des salariés de Tefal (03/04). La proposition de loi était déposée depuis le 20/02 et la presse couvrait les PFAS depuis février 2023.",
    'detail': "Pour L'Oréal, l'alerte dit que le sujet arrive dans l'hémicycle. Un suivi des travaux de commission le savait déjà. "
    "Le ton n'a jamais été tendu (z proche de 0). L'exemption des ustensiles de cuisine est venue de la mobilisation de SEB, "
    "pas d'un choc de tension visible. Au Sénat, alerte lisible le 02/06/2024, après le vote du 30/05 : plus tard. "
    "Les données de l'Assemblée s'arrêtent le 07/06/2024 : la lecture définitive (20/02/2025) est hors champ."},
 'perturbateurs': {'verdict': 'rien', 'resume':
    "31 interventions à l'Assemblée et 4 au Sénat en neuf ans dans l'échantillon. Une seule alerte (mars 2021, 3 interventions). "
    "Trop peu de texte pour un signal.", 'detail': ''},
 'neonics': {'verdict': 'plus tard', 'resume':
    "2016 : alerte lisible le 20/03/2016, après le vote de l'Assemblée du 17/03. 2020 : alerte lisible le 27/09/2020, après l'annonce "
    "du gouvernement (05/08) et le dépôt du projet de loi (03/09), neuf jours avant le vote (06/10). Loi Duplomb : alerte lisible le "
    "02/02/2025, après le vote du Sénat (28/01).",
    'detail': "Le choc public le plus fort, la pétition à plus d'un million de signatures (20/07/2025), ne laisse aucune trace : "
    "le Sénat ne siégeait plus sur le sujet. Le vote des conclusions de la commission mixte paritaire (CMP) au Sénat (02/07/2025) ne déclenche rien. "
    "Le ton reste sous celui du thème climat, énergie à chaque alerte. Pour un industriel de l'agrochimie ou du sucre, rien que l'agenda ne disait déjà."},
 'retraites': {'verdict': 'plus tard', 'resume':
    "Attention lisible le 29/01/2023, après la présentation (10/01) et la première grève (19/01). Aucun choc de tension avant le 49.3 "
    "(16/03/2023). Le seul choc est lisible le 26/03/2023, après le 49.3 et la censure rejetée à 9 voix (20/03).",
    'detail': "Pire qu'inutile pour le choix de procédure : en février 2023, la tension du cas est sous celle du thème retraites, social "
    "(z = -1,8 la semaine du 13/02). Un gouvernement aurait pu y lire un climat calme. La semaine du 49.3 ne compte que 2 interventions "
    "du cas dans l'échantillon de l'Assemblée. Le compte des voix, qui a décidé du 49.3, n'est pas dans ces données."},
 'italie2018': {'verdict': 'plus tard', 'resume':
    "Attention lisible le 14/10/2018, après le déficit à 2,4 % (27/09) et la presse (28/09). Choc de tension lisible le 25/11/2018, "
    "après le pic du spread (327 points de base le 18/10) et le rejet par la Commission (23/10).",
    'detail': "Pour un investisseur en dette italienne, le spread a bougé avant le Parlement à chaque étape. Aucun signal de détente avant "
    "l'accord du 19/12 : la tension baisse la semaine même de l'accord. Les groupes sont nommés dans le texte (préfixe) : "
    "le Mouvement 5 étoiles (M5S), au gouvernement, est le moins en colère (1,7 % des mots), le Parti démocrate (PD) et le groupe mixte "
    "les plus en colère (2,4 % et 2,7 %). C'est l'écart attendu entre majorité et opposition, pas une information de marché. "
    "Fausses alertes : 5,4 par an hors épisode, car les mots du budget reviennent chaque automne."},
 'brexit': {'verdict': 'rien', 'resume':
    "L'attention est haute tout l'automne 2018. Le seul choc de tension est lisible le 23/12/2018, après le report du vote (10/12). "
    "Aucun choc avant les votes du 15/01, 12/03 et 29/03/2019.",
    'detail': "L'indicateur ne dit rien de l'écart des votes (230, 149, puis 58 voix), qui était la vraie variable pour un investisseur. "
    "La base de comparaison monte avec le sujet, donc le z baisse quand le débat devient permanent. 3,7 fausses alertes par an."},
 '_global': [
    "Attention : elle suit l'ordre du jour. Elle s'allume la semaine du débat, que l'agenda parlementaire annonce avant. Dans aucun cas elle ne devance le premier article de presse.",
    "Tension : quatre chocs en six cas (superprofits, retraites, Italie, Brexit). Un seul arrive avant une décision : superprofits, trois jours avant le 49.3 d'octobre 2022, quand les grèves des raffineries étaient déjà en une. Les trois autres arrivent après.",
    "Bruit : sur les sujets rares (PFAS, néonicotinoïdes, superprofits), presque aucune fausse alerte (0 à 0,2 par an). Sur les sujets larges (retraites, budget italien, Brexit), 2 à 5 par an.",
    "Ce qui reste utile : un résumé de semaine lisible le dimanche (qui parle du sujet, combien, sur quel ton, avec les phrases). C'est un outil de suivi, pas d'alerte précoce.",
    "Ce qui manque pour une décision : le compte des voix, les groupes en France (presque jamais nommés dans le texte), et les travaux de commission, absents des données.",
 ],
 '_uncertain': [
    "Échantillon d'environ 70 % par chambre et par année : les petits comptes (3 à 13 interventions) bougent d'une semaine à l'autre.",
    "Les mots du cas sont choisis à la main ; en italien, « deficit » et « commissione europea » attrapent aussi d'autres débats.",
    "Assemblée nationale arrêtée au 07/06/2024 : les suites à l'Assemblée des PFAS (2025) et de la loi Duplomb sont hors champ.",
    "Le proxy de colère (lexique NRC) n'est pas validé sur ces cas précis.",
    "Délai réel de publication des comptes rendus non mesuré ; nous supposons une lecture le dimanche de la semaine.",
    "Certaines dates sont lues sur la page source, d'autres seulement vues en résultat de recherche (colonne verif de cases.csv : lu, liste, non).",
 ],
}
for cid, v in VERDICTS.items():
    if cid in R['cases']: R['cases'][cid]['verdict'] = v
R['answer'] = VERDICTS.get('_answer', '')
clean = {k: v if k != 'cases' else {c: {**d, 'episodes': [{kk: vv for kk, vv in e.items() if kk != 'png'} for e in d['episodes']]}
                                   for c, d in v.items()} for k, v in R.items()}
json.dump(clean, open(O / 'results.json', 'w'), ensure_ascii=False, indent=1)


def esc(x):
    return str(x).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


CSS = """:root{--bg:#fbfaf7;--fg:#1d1d1f;--mut:#666;--line:#e4e1da;--card:#fff;--acc:#e08a00}
@media (prefers-color-scheme: dark){:root:not([data-theme=light]){--bg:#16161a;--fg:#ececec;--mut:#a0a0a0;--line:#33333a;--card:#1f1f24}}
:root[data-theme=dark]{--bg:#16161a;--fg:#ececec;--mut:#a0a0a0;--line:#33333a;--card:#1f1f24}
body{background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,system-ui,sans-serif;margin:0;padding:24px 16px}
main{max-width:920px;margin:0 auto}h1{font-size:24px;margin:0 0 8px}h2{font-size:19px;margin:36px 0 6px;border-top:1px solid var(--line);padding-top:20px}
h3{font-size:15px;margin:16px 0 4px}.ans{font-size:18px;font-weight:600;margin:12px 0}.rule{border-left:3px solid var(--acc);padding:6px 12px;background:var(--card);font-size:14px}
.mut{color:var(--mut);font-size:13px}img{max-width:100%;background:#fff;border-radius:6px}table{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0}
td,th{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}.v{display:inline-block;padding:2px 8px;border-radius:10px;background:var(--acc);color:#000;font-weight:600;font-size:13px}
a{color:inherit}.alert{font-size:13px;margin:2px 0}"""
h = [f"<!doctype html><html lang=fr><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
     f"<title>Backtests de décision</title><style>{CSS}</style></head><body><main>",
     "<h1>Backtests de décision sur six cas réels</h1>", f"<p class=ans>{esc(R['answer'])}</p>",
     "<p class=rule>Règle : le signal est calculé uniquement sur les données du concours (train.parquet, italy.parquet). "
     "Les sources externes servent seulement de repères de comparaison (dates de décision, dates de presse, issues). "
     "Elles ne sont jamais une entrée du signal et n'enrichissent jamais les interventions (aucune donnée externe sur les orateurs ou les partis).</p>",
     f"<p class=mut>Méthode. Interventions substantielles (plus de 5 mots, pas vidéo, pas procédurales, au moins un mot du lexique NRC). "
     f"Par chambre et par semaine : attention = part des interventions qui contiennent les mots du cas ; tension = colère moyenne "
     f"(ctx_negative_high_arousal_fraction, part des mots négatifs et intenses) de ces interventions. Alerte attention : au moins {ATT_N} interventions "
     f"et z binomial au moins {ATT_Z:g} contre les {TRAIL_ATT} semaines de séance précédentes. Alerte tension : au moins {TEN_N} interventions "
     f"et colère au moins {TEN_Z:g} erreurs types au-dessus du thème du cas sur les {TRAIL_TEN} semaines précédentes. "
     "Une alerte est lisible le dimanche de sa semaine. Les données sont un échantillon d'environ 70 % : les comptes réels sont plus grands d'environ 40 %. "
     "Groupe politique : seulement quand le texte le dit (préfixe de groupe en Italie, auto-déclaration en France, rare).</p>"]
for cid, d in R['cases'].items():
    v = d.get('verdict', {})
    h.append(f"<h2>{esc(d['titre'])}</h2><p class=mut>Décideur : {esc(d['decideur'])}. Mots du cas : <code>{esc(d['keywords'])}</code></p>")
    if v: h.append(f"<p><span class=v>{esc(v.get('verdict', ''))}</span> {esc(v.get('resume', ''))}</p>")
    pts = [p for p in DP if p['case'] == cid]
    if pts:
        h.append("<h3>Points de décision et repères de presse</h3><table><tr><th>date</th><th>repère</th><th>type</th><th>source</th></tr>")
        for p in sorted(pts, key=lambda p: p['date']):
            u = p.get('url', '')
            h.append(f"<tr><td>{p['date']}</td><td><b>{esc(p['code'])}</b> {esc(p['label'])}</td><td>{esc(p['kind'])}</td>"
                     f"<td>{f'<a href={chr(34)}{esc(u)}{chr(34)}>lien</a>' if u else 'aucune'} ({ {'lu': 'page lue', 'liste': 'vue en recherche', 'non': 'non vérifiée'}.get(p.get('verif'), '') })</td></tr>")
        h.append("</table>")
    for e in d['episodes']:
        h.append(f"<h3>{NAME[e['chambre']]}, {e['debut'][:7]} à {e['fin'][:7]}</h3>"
                 f"<p class=mut>{e['n_rows_case']} interventions du cas sur {e['n_weeks']} semaines de séance. Thème de référence : {e['theme_reference']}. "
                 f"Fausses alertes hors épisode : {e['false_alarms_per_year']} par an. Traits pointillés noirs : décisions. Traits orange : début de la semaine d'alerte. Codes : D décision, P presse, E événement (tableau ci-dessus).</p>"
                 f"<img alt='attention et tension' src='data:image/png;base64,{e['png']}'>")
        if e['alerts']:
            for a in e['alerts']:
                h.append(f"<p class=alert>Alerte {a['type']}, lisible le {a['lisible_le']} : {esc(a['texte'])}</p>")
        else:
            h.append("<p class=alert>Aucune alerte dans l'épisode.</p>")
        if e['groupes']:
            h.append("<p class=mut>Groupes indiqués dans le texte : " + ", ".join(f"{g['groupe']} {g['n']} interventions, colère {g['colere_pct']} %" for g in e['groupes'][:8]) + ".</p>")
    if v.get('detail'): h.append(f"<p>{esc(v['detail'])}</p>")
if VERDICTS.get('_global'):
    h.append(f"<h2>Jugement d'ensemble</h2>" + ''.join(f"<p>{esc(x)}</p>" for x in VERDICTS['_global']))
if VERDICTS.get('_uncertain'):
    h.append("<h2>Ce qui reste incertain</h2><ul>" + ''.join(f"<li>{esc(x)}</li>" for x in VERDICTS['_uncertain']) + "</ul>")
h.append("</main></body></html>")
open(O / 'decisions.html', 'w', encoding='utf-8').write(''.join(h))
print('ok')
