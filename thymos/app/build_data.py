"""Thymos prototype data: every value read from the hackathon result files, written to data.js with its source file.
Run: /Users/magloireguillet/Code/Democracy-AI/.venv/bin/python -I build_data.py"""
import json, re, pathlib, math
import duckdb, numpy as np, pandas as pd
import statsmodels.formula.api as smf

H = pathlib.Path('/Users/magloireguillet/Downloads/hackathon'); E = H / 'eda-v2'; N = H / 'nuit'; CA = E / 'cache'
OUT = pathlib.Path(__file__).resolve().parent / 'data.js'
SRC = ['assemblee', 'senat', 'italia', 'uk_commons', 'us_congress']
NAME = {'assemblee': 'Assemblée nationale', 'senat': 'Sénat', 'italia': 'Camera dei deputati', 'uk_commons': 'House of Commons', 'us_congress': 'U.S. Congress'}
SHORT = {'assemblee': 'Assemblée', 'senat': 'Sénat', 'italia': 'Camera', 'uk_commons': 'Commons', 'us_congress': 'Congress'}
J = lambda p: json.load(open(p))
rel = lambda p: str(p).replace(str(H) + '/', '')
fr = lambda x: str(x).replace('.', ',')
r2 = lambda x, k=3: None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), k)

trends = J(E / 'trends.json'); pro = J(E / 'prospective/results.json'); par = J(E / 'partis/results.json')
ann = J(E / 'annonce/results.json'); bt = J(E / 'backtest/results.json'); sp = J(E / 'spreads/results.json')
st = J(E / 'sort-textes/results.json'); de = J(E / 'decisions/results.json')
D = {'chambers': [{'id': s, 'name': NAME[s], 'short': SHORT[s]} for s in SRC], 'unit': 'colère = part des mots à valence négative et arousal élevé (lexique NRC), en % des mots'}

# ---- substantive rows exactly as eda-v2/trends.py
con = duckdb.connect(); con.execute("SET threads=8; SET memory_limit='9GB'")
LB = """CASE WHEN n_words<=3 THEN '1-3' WHEN n_words<=10 THEN '4-10' WHEN n_words<=30 THEN '11-30'
        WHEN n_words<=100 THEN '31-100' ELSE '100+' END"""
SEL = f"""SELECT p.id, p.source, p.year, TRY_CAST(substr(p.date,6,2) AS INT) AS mo, {LB} AS lenbin, t.theme, t.category, p.n_words,
    p.is_video, p.date AS date, p.nrc_hit_count_log = 0 AS nohit, p.ctx_negative_high_arousal_fraction AS g, p.clean_text AS txt"""
con.execute(f"""CREATE TABLE allrows AS {SEL} FROM '{CA / 'train.parquet'}' p JOIN '{CA / 'train_tags.parquet'}' t USING (id)
    UNION ALL {SEL} FROM '{CA / 'italy.parquet'}' p JOIN '{CA / 'italy_tags.parquet'}' t USING (id)""")
con.execute("""CREATE TABLE sub AS SELECT *, year + (CASE WHEN mo BETWEEN 1 AND 12 THEN (mo - .5) / 12 ELSE .5 END) AS t FROM allrows
    WHERE n_words > 5 AND NOT is_video AND category NOT IN ('chair_procedural','formula_opinion','placeholder') AND NOT nohit AND year IS NOT NULL""")
SUBSRC = 'eda-v2/cache/train.parquet + italy.parquet (lignes substantielles, règle de eda-v2/trends.py)'

m = con.execute("""SELECT source, year, mo, avg(g)*100, count(*) FROM sub WHERE mo BETWEEN 1 AND 12 GROUP BY ALL HAVING count(*)>=80 ORDER BY ALL""").fetchall()
y = con.execute("""SELECT source, year, avg(g)*100, count(*) FROM sub GROUP BY ALL HAVING count(*)>=300 ORDER BY ALL""").fetchall()
D['monthly'] = {'source': SUBSRC + ', mois avec au moins 80 lignes', 'data': {s: [[f'{a}-{b:02d}', r2(v), n] for (ss, a, b, v, n) in m if ss == s] for s in SRC}}
D['yearly'] = {'source': SUBSRC + ', années avec au moins 300 lignes', 'data': {s: [[a, r2(v), n] for (ss, a, v, n) in y if ss == s] for s in SRC}}

# ---- trends (slope per decade, points of % of words)
D['trends'] = {'source': 'eda-v2/trends.json (trends, g = colère; pente par décennie, IC 95 %, contrôles longueur et thème)', 'data': {}}
for s in SRC:
    o = {}
    for w, k in [('2008-2019', 'w'), ('toute la période', 'full')]:
        t = trends['trends'].get(f'{s}|{w}')
        if t: o[k] = {'slope': r2(t['g'][0] * 100), 'ci': r2(t['g'][1] * 100), 'mean': r2(t['g'][2] * 100), 'n': t['n'], 'span': t['span']}
    D['trends']['data'][s] = o
# raw (no theme control) vs theme-adjusted slope, 2008-2019, same rows
raw = {}
for s in SRC:
    d = con.execute(f"SELECT g*100 AS g, t, lenbin, theme FROM sub WHERE source='{s}' AND year BETWEEN 2008 AND 2019").df()
    a = smf.ols('g ~ t', d).fit(cov_type='HC1'); b = smf.ols('g ~ t + C(lenbin) + C(theme)', d).fit(cov_type='HC1')
    raw[s] = {'raw': [r2(a.params['t'] * 10), r2(a.bse['t'] * 19.6)], 'adj': [r2(b.params['t'] * 10), r2(b.bse['t'] * 19.6)], 'n': len(d)}
D['rawadj'] = {'source': SUBSRC + ', OLS HC1 recalculé par build_data.py (brut: g ~ t; à thème égal: + longueur + thème)', 'data': raw}
D['decomp'] = {'source': 'eda-v2/trends.json (decomp)', 'data': {k: {'delta': r2(v['delta'] * 100), 'composition': r2(v['composition'] * 100), 'within': r2(v['within'] * 100), 'nA': v['nA'], 'nB': v['nB']} for k, v in trends['decomp'].items()}}
D['breaks'] = {'source': 'eda-v2/trends.json (break_years)', 'data': trends['break_years']}

# ---- June 2022
D['juin2022'] = {'source': 'eda-v2/prospective/results.json (juin2022_semestres, juin2022_did_2021_base, juin2022_pente_ecart_par_an)',
    'did': r2(pro['juin2022_did_2021_base'][0], 2), 'ci': r2(pro['juin2022_did_2021_base'][1], 2),
    'slope_gap': [r2(pro['juin2022_pente_ecart_par_an'][0], 2), r2(pro['juin2022_pente_ecart_par_an'][1], 2)],
    'sem': [{'s': x['semestre'], 'an': r2(x['assemblee']), 'se': r2(x['senat']), 'gap': r2(x['ecart']), 'ic': r2(x['ic']), 'na': x['na'], 'ns': x['ns']} for x in pro['juin2022_semestres']],
    'senat2024': {k: r2(v) if isinstance(v, float) else v for k, v in pro['senat_2024_2026'].items()}}
D['placebo'] = {'source': 'eda-v2/trends.json (did, colère, points de %)', 'data': {k: [r2(v['g'][0] * 100, 2), r2(v['g'][1] * 100, 2)] for k, v in trends['did'].items()}}

# ---- government vs opposition
D['switches'] = {'source': 'eda-v2/partis/results.json (changements)', 'data': [
    {'chambre': c['chambre'], 'event': c['evenement'], 'date': c['date'], 'groupe': g['groupe'], 'nom': par['groupes_noms'].get(g['groupe'], g['groupe']),
     'avant': g['avant'], 'avant_ic': g['avant_ic'], 'n_avant': g['n_avant'], 'apres': g['apres'], 'apres_ic': g['apres_ic'], 'n_apres': g['n_apres'],
     'camp_avant': g['camp_avant'], 'camp_apres': g['camp_apres'], 'ecart': g['ecart'], 'ecart_ic': g['ecart_ic']}
    for c in par['changements'] for g in c['groupes'] if g['camp_avant'] and g['camp_apres'] and g['camp_avant'] != g['camp_apres']]}
D['oppeffect'] = {'source': 'eda-v2/partis/results.json (effet_opposition_intra_groupe)', 'data': {k: {'eff': r2(v['effet_opp'], 2), 'ic': r2(v['ic'], 2), 'n': v['n'], 'groupes': v['groupes_qui_changent']} for k, v in par['effet_opposition_intra_groupe'].items()}}
D['m5s'] = {'source': 'eda-v2/partis/results.json (polarisation, Italie)', 'data': [{'annee': p['annee'], 'plus_en_colere': p['plus_en_colere'], 'ecart': p['ecart_max_min']} for p in par['polarisation'] if p['chambre'] == 'italia']}
D['campglobal'] = {'source': 'eda-v2/partis/results.json (camp_global)', 'data': {c: {k: {'colere': v['colere'], 'ic': v['colere_ic'], 'n': v['n']} for k, v in d.items()} for c, d in par['camp_global'].items()}}

# ---- horizon scanning
D['horizon'] = {'source': 'eda-v2/prospective/results.json (horizon, horizon_flags); pentes en points par décennie, IC 95 %, q = correction tests multiples', 'data': [
    {'w': h['window'], 's': h['source'], 'theme': h['theme'], 'n': h['n'], 'anger': r2(h['anger_slope']), 'anger_ci': r2(h['anger_ci']), 'anger_q': r2(h['anger_q']),
     'att': r2(h['att_slope']), 'att_ci': r2(h['att_ci']), 'att_q': r2(h['att_q']), 'att_mean': r2(h['att_mean']), 'anger_mean': r2(h['anger_mean'])} for h in pro['horizon']],
    'flags': pro['horizon_flags']}

# ---- persistence
D['halflife'] = {'source': 'eda-v2/prospective/results.json (persistence.<chambre>.mois)', 'data': {s: {'hl': r2(v['mois']['half_life'], 2), 'ci': [r2(v['mois']['half_life_ci'][0], 2), r2(v['mois']['half_life_ci'][1], 2)], 'rho': r2(v['mois']['rho'], 2), 'n': v['mois']['n_periods']} for s, v in pro['persistence'].items()}}

# ---- scenarios
cas = pro['scenarios']['cas']
D['scenarios'] = {'source': 'eda-v2/prospective/results.json (scenarios.cas)', 'data': [
    {'id': k, 'pt': [r2(x, 2) for x in v['effet_pt']], 'pct': [r2(x, 1) for x in v.get('effet_rel_pct', [])] or None, 'hyp': v['hyp']} for k, v in cas.items()],
    'repere_2017': [r2(x, 2) for x in cas['B_majorite_retrouvee']['repere_2017']], 'base_avant': r2(pro['scenarios']['base_assemblee_avant'], 2)}

# ---- what Thymos does not announce
fw = [t for fam in ['disorder', 'agenda', 'escalation', 'groups'] for t in ann[fam]]
def key(t): return t.get('x_vs_ar') or t.get('x_vs_theme_mean')
qs = [key(t)['q'] for t in fw]
oos = bt['out_of_sample']['combined']; oth = bt['out_of_sample']['test sur les autres']
D['limits'] = {'data': [
    {'id': 'forward', 'title': 'Tests d\'annonce', 'n': len(fw), 'stat': f"{sum(q < 0.10 for q in qs)} sur {len(fw)}", 'detail': 'tests où la colère améliore la prévision au-delà du passé de la série (q < 0,10)', 'min_q': r2(min(qs), 2), 'src': 'eda-v2/annonce/results.json (disorder, agenda, escalation, groups: x_vs_ar, x_vs_theme_mean)'},
    {'id': 'crises', 'title': 'Crises gouvernementales', 'n': oos['events'], 'stat': f"{oos['hits']} sur {oos['events']}", 'detail': f"alertes justes, contre {fr(r2(oos['expected_by_chance'], 1))} attendues au hasard (p = {fr(r2(oos['p_value'], 2))}), {fr(r2(oth['false_alarms_per_year'], 1))} fausses alertes par an hors Italie", 'src': 'eda-v2/backtest/results.json (out_of_sample)'},
    {'id': 'spreads', 'title': 'Écarts de taux souverains', 'n': sp['grid']['n_tests'], 'stat': f"{sp['grid']['n_p05']} sur {sp['grid']['n_tests']}", 'detail': f"tests à p < 0,05, contre {fr(sp['grid']['expected_p05'])} attendus au hasard; {sp['grid']['n_q10']} après correction", 'src': 'eda-v2/spreads/results.json (grid)'},
    {'id': 'bills', 'title': 'Sort des textes de loi', 'n': st['lead']['f_493|g_first']['n1'] + st['lead']['f_493|g_first']['n0'], 'stat': f"AUC {fr(r2(st['lead']['f_493|g_first']['auc'], 2))}", 'detail': f"la colère au premier débat ne distingue pas les textes passés au 49.3 (p = {fr(r2(st['lead']['f_493|g_first']['p'], 2))}; 0,5 = hasard)", 'src': 'eda-v2/sort-textes/results.json (lead.f_493|g_first)'},
    {'id': 'press', 'title': 'Presse et décisions', 'n': len(de['cases']), 'stat': f"{sum('avant' in v['verdict']['verdict'] for v in de['cases'].values())} sur {len(de['cases'])}", 'detail': 'cas réels où l\'indicateur aurait devancé la presse ou une décision', 'answer': de['answer'], 'cases': [{'titre': v['titre'], 'verdict': v['verdict']['verdict'], 'resume': v['verdict']['resume']} for v in de['cases'].values()], 'src': 'eda-v2/decisions/results.json (answer, cases)'},
    {'id': 'contagion', 'title': 'Contagion entre parlements', 'n': pro['diffusion']['n_tests'], 'stat': f"{pro['diffusion']['n_sig_lead_q']} sur {pro['diffusion']['n_tests']}", 'detail': 'couples où une chambre devance une autre après correction', 'src': 'eda-v2/prospective/results.json (diffusion)'},
]}
D['spreadsPrimary'] = [{'src': x['src'], 'lag': x['lag'], 'y': x['y'], 'r': x['r'], 'lo': x['lo'], 'hi': x['hi'], 'p': x['p'], 'q_bh': x['q_bh'], 'band95': x['band95'] if x['band95'] == x['band95'] else None, 'n': x['n']} for x in sp['primary'] if x['y'] == 'vol']
D['genai'] = {'source': 'eda-v2/prospective/results.json (genai)', 'data': {s: {'r': r2(v['rapport'], 2), 'ci': [r2(v['rapport_ci'][0], 2), r2(v['rapport_ci'][1], 2)], 'placebo': r2(v['placebo_rapport'], 2)} for s, v in pro['genai'].items() if isinstance(v, dict) and 'rapport' in v}}

# ---- model
cor = pd.read_csv(N / 'correlations.csv')
def c(tg, sc, a, b): return r2(cor[(cor.target == tg) & (cor.scope == sc) & (cor.a == a) & (cor.b == b)].r.iloc[0], 2)
D['model'] = {'source': 'nuit/correlations.csv (accord de k4_v3_fixed avec k3_distill, composant indépendant), nuit/final/REASON.txt, nuit/components/DESCRIPTIONS.txt',
    'agree': {s: {'V': c('V', s, 'k4_v3_fixed', 'k3_distill'), 'A': c('A', s, 'k4_v3_fixed', 'k3_distill'), 'V5': c('V', s, 'k4_v3_fixed', 'k5_committee'), 'A5': c('A', s, 'k4_v3_fixed', 'k5_committee')} for s in ['assemblee', 'senat', 'uk_commons', 'us_congress']},
    'v1v3': {'V': c('V', 'all', 'v1', 'v3'), 'A': c('A', 'all', 'v1', 'v3')}, 'k4v3': {'V': c('V', 'all', 'k4_v3_fixed', 'v3'), 'A': c('A', 'all', 'k4_v3_fixed', 'v3')},
    'versions': [
        {'id': 'v1', 'label': 'v1', 'text': 'première soumission notée'},
        {'id': 'v3', 'label': 'v3', 'text': 'seul fichier au score connu; 86 725 tours de présidence à valeur constante'},
        {'id': 'k4', 'label': 'k4 livré', 'text': 'v3 corrigé: présidences graduées, formules courtes re-notées, textes identiques alignés; livré le 29/11/2026 à 11:21', 'shipped': True}]}
# speech card: one real test row with its k4 and k3 scores
k4 = pd.read_csv(N / 'components/k4_v3_fixed.csv'); k3 = pd.read_csv(N / 'components/k3_distill.csv')
HON = re.compile(r"(?:^|[^\w])(M\.|MM\.|Mme|Mmes|Mr\.?|Mrs\.?|Ms\.?|Sen\.|Senator|Rep\.|Representative|Speaker|On\.|onorevole|ministre|ministro|Minister|Président|Presidente|President|Member for|hon\.|Friend|gentleman|gentlewoman|colleague|senatore|deputato|collègue|rollcall|seduta|ordine del giorno|Chairman|Madam)(?=[\s,.;:]|$)", re.I)
NAMEPAIR = re.compile(r"(?<=\w )[A-ZÉ][a-zéèï\-]+(?:-[A-ZÉ][a-zé]+)? [A-ZÉ][a-zéè]+")
def clean(t):
    t = re.sub(r'\([^)]*\)|\[[^\]]*\]', '', t or ''); t = re.sub(r'\s+', ' ', t).strip()
    keep = []
    for i, x in enumerate(re.split(r'(?<=[.!?…])\s+', t)):
        if i == 0 and re.match(r'^[A-Z][a-z]+(,| to | and )', x): continue
        if HON.search(x) or NAMEPAIR.search(x) or re.search(r'\b[A-ZÉ]{3,}\b', x) or re.search(r'\b(gentleman|gentlewoman|colleague from|senatore|deputato)\b', x, re.I):
            if keep: break
            continue
        keep.append(x.lstrip('., '))
        if len(' '.join(keep).split()) >= 22: break
    w = ' '.join(keep).split()
    if len(w) < 12: return None
    return ' '.join(w[:48]) + ('…' if len(w) > 48 else '')
cand = con.execute(f"""SELECT p.id, p.source, p.date, p.clean_text FROM '{CA / 'test.parquet'}' p WHERE p.source='assemblee' AND p.n_words BETWEEN 25 AND 50
    AND p.ctx_negative_high_arousal_fraction > 0.06 AND NOT p.is_video ORDER BY hash(p.id) LIMIT 200""").fetchall()
for i, s, dt, tx in cand:
    t = clean(tx)
    if t:
        a = k4[k4.id == int(i)].iloc[0]; b = k3[k3.id == int(i)].iloc[0]
        D['model']['speech'] = {'id': int(i), 'chambre': s, 'date': dt, 'text': t, 'V': r2(a.iloc[1]), 'A': r2(a.iloc[2]), 'V_k3': r2(b.iloc[1]), 'A_k3': r2(b.iloc[2]),
                                'src': 'eda-v2/cache/test.parquet (texte), nuit/components/k4_v3_fixed.csv et k3_distill.csv (scores)'}
        break

# ---- example sentences for drawers (text only, no names, procedural rows excluded by the substantive rule)
def pool(where, part, k=3, per=40):
    rows = con.execute(f"""WITH q AS (SELECT {part} AS key, txt, g, date, quantile_cont(g, .85) OVER (PARTITION BY {part}) AS p85 FROM sub WHERE {where} AND n_words BETWEEN 18 AND 90)
        SELECT key, txt, g, date FROM (SELECT *, row_number() OVER (PARTITION BY key ORDER BY hash(txt)) rn FROM q WHERE g >= p85) WHERE rn <= {per}""").fetchall()
    out = {}
    for kk, tx, g, dt in rows:
        t = clean(tx)
        if t and len(out.setdefault(kk, [])) < k: out[kk].append({'t': t, 'g': r2(g * 100, 2), 'd': str(dt)[:10]})
    return out
D['ex_year'] = {'source': SUBSRC + ', phrases parmi les 15 % les plus en colère de la cellule chambre x année', 'data': pool('TRUE', "source || '|' || year")}
D['ex_theme'] = {'source': SUBSRC + ', phrases parmi les 15 % les plus en colère de la cellule chambre x thème', 'data': pool('TRUE', "source || '|' || theme")}
D['ex_sem'] = {'source': SUBSRC + ', phrases parmi les 15 % les plus en colère du semestre', 'data': pool("source IN ('assemblee','senat') AND year BETWEEN 2021 AND 2024 AND mo BETWEEN 1 AND 12", "source || '|' || year || (CASE WHEN mo<=6 THEN 'S1' ELSE 'S2' END)")}
D['model_version'] = 'k4_v3_fixed (nuit/final/submission.csv)'
OUT.write_text('window.THYMOS = ' + json.dumps(D, ensure_ascii=False, separators=(',', ':')) + ';\n')
print('wrote', OUT, OUT.stat().st_size, 'bytes'); print(json.dumps(D['trends']['data'], ensure_ascii=False)); print(D['limits']); print(D['model']['agree'], D['model'].get('speech'))
