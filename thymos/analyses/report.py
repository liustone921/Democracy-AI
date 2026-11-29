"""Builds report.html (self-contained, French) from results.json and fig/*.png. Run after eda_v2.py."""
import base64, json, pathlib, html
W = pathlib.Path('/Users/magloireguillet/Downloads/hackathon/eda-v2')
R = json.load(open(W / 'results.json'))
NAME = {'assemblee': 'Assemblée', 'senat': 'Sénat', 'italia': 'Camera (Italie)', 'uk_commons': 'Commons', 'us_congress': 'Congress'}
SRC = ['assemblee', 'senat', 'italia', 'uk_commons', 'us_congress']
TNAME = {"economy": "Économie", "finance": "Finances publiques", "social": "Retraites, social", "immigration": "Immigration",
         "europe": "Europe", "climate": "Climat, énergie", "health": "Santé", "institutions": "Institutions",
         "defense": "International, défense", "digital": "Numérique, IA"}
BINS = ['1-3', '4-10', '11-30', '31-100', '100+']
f2 = lambda x, n=3: '' if x is None else f'{x:.{n}f}'.replace('.', ',')
pc = lambda x, n=1: f'{x:.{n}f}'.replace('.', ',') + ' %'
num = lambda x: f'{x:,}'.replace(',', ' ')
esc = html.escape

def img(name):
    return f'<img alt="{name}" src="data:image/png;base64,{base64.b64encode((W / "fig" / f"{name}.png").read_bytes()).decode()}">'

def table(head, rows):
    h = ''.join(f'<th>{esc(str(c))}</th>' for c in head)
    b = ''.join('<tr>' + ''.join(f'<td>{esc(str(c))}</td>' for c in r) + '</tr>' for r in rows)
    return f'<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'

S = []
def section(i, title, finding, body):
    S.append(f'<section id="q{i}"><h2>{i}. {title}</h2><p class="finding">{finding}</p>{body}</section>')

# ---- Q1
fam = R['q1_family_r2']; rb = R['q1_r2_by_bin_nrc_V_mean']; ra = R['q1_r2_by_bin_nrc_A_mean']
cells = R['q1_cell_r2']['nrc_V_mean']; worst = min(cells.items(), key=lambda kv: kv[1][0])
cells_a = R['q1_cell_r2']['nrc_A_mean']; worst_a = min(cells_a.items(), key=lambda kv: kv[1][0])
hardbin = min(rb, key=rb.get)
sp = R['q1_spearman']
section(1, 'Ce qui explique les proxys nrc_V_mean et nrc_A_mean',
  f"Sans les familles NRC (lexique Valence Arousal Dominance du National Research Council Canada) et ctx, un modèle n'explique que R² = {f2(fam['nrc_V_mean']['A+D+F+G (sans NRC ni ctx)'],2)} de la valence et {f2(fam['nrc_A_mean']['A+D+F+G (sans NRC ni ctx)'],2)} de l'arousal ; la case la plus dure est {NAME[worst[0].split('|')[0]]} {worst[0].split('|')[1]} mots (R² = {f2(worst[1][0],2)}).",
  f"""<p>Méthode : échantillon de {num(R['q1_sample'])} lignes du train, lignes sans mot NRC retirées (leur score vaut 0,5 par défaut), gradient boosting par histogrammes, 30 % tenus à part. R² = part de variance expliquée.</p>
  {img('q1_r2_cells')}
  {table(['Familles de variables', 'R² valence', 'R² arousal'], [[k, f2(fam['nrc_V_mean'][k], 3), f2(fam['nrc_A_mean'][k], 3)] for k in fam['nrc_V_mean']])}
  {table(['Longueur (mots)'] + BINS, [['R² valence'] + [f2(rb.get(b), 2) for b in BINS], ['R² arousal'] + [f2(ra.get(b), 2) for b in BINS],
     ['Écart-type valence'] + [f2(R['q1_std_by_bin']['nrc_V_mean'].get(b), 3) for b in BINS],
     ['% sans mot NRC'] + [pc(R['q1_nohit_by_bin'].get(b) or 0) for b in BINS]])}
  <p>Variables les plus liées à nrc_V_mean (Spearman) : {', '.join(f'{c} ({f2(v,2)})' for c, _, v in sp['nrc_V_mean'][:5])}. Hors NRC et ctx : {', '.join(f'{c} ({f2(v,2)})' for c, _, v in sp['nrc_V_mean_nonleak'][:4])}.</p>
  <p>Pour nrc_A_mean : {', '.join(f'{c} ({f2(v,2)})' for c, _, v in sp['nrc_A_mean'][:5])}. Hors NRC et ctx : {', '.join(f'{c} ({f2(v,2)})' for c, _, v in sp['nrc_A_mean_nonleak'][:4])}.</p>
  <p>La famille ctx seule rend R² = {f2(fam['nrc_V_mean']['H ctx seul'],2)} et {f2(fam['nrc_A_mean']['H ctx seul'],2)} : elle est un quasi double des proxys. Case arousal la plus dure : {NAME[worst_a[0].split('|')[0]]} {worst_a[0].split('|')[1]} mots (R² = {f2(worst_a[1][0],2)}).</p>""")

# ---- Q2
top = R['q2_top30']
section(2, 'Doublons et formules courtes',
  f"Le découpage train et test se fait par texte : {pc(R['q2_train_dup_rows'])} des lignes du train et {pc(R['q2_test_dup_rows'])} du test ont un doublon dans leur propre fichier, mais seulement {pc(R['q2_share_test_in_train'],2)} des lignes du test ont leur texte exact dans le train ({pc(R['q2_share_test_near_in_train'])} si l'on ignore la ponctuation).",
  f"""<p>Normalisation : forme de compatibilité Unicode (NFKC), minuscules, espaces réduits. Les 30 textes courts les plus fréquents couvrent {pc(R['q2_top30_share_test'])} du test.</p>
  {img('q2_overlap')}
  {table(['Chambre', 'Test : texte vu dans le train', 'Test : 5 mots ou moins', 'dont vus dans le train'],
     [[NAME[s], pc(R['q2_in_train_by_source'][s]), pc(R['q2_short5_by_source'][s]), pc(R['q2_short5_in_train_by_source'].get(s, 0))] for s in SRC if s in R['q2_in_train_by_source']])}
  <p>Quasi-doublons (ponctuation ignorée) : {', '.join(f'{NAME[s]} {pc(v)}' for s, v in R['q2_near_in_train_by_source'].items())} ; parmi les lignes de 5 mots ou moins : {', '.join(f'{NAME[s]} {pc(v)}' for s, v in R['q2_short5_near_in_train_by_source'].items())}. Exemple : « Très bien ! » apparaît {R['q2_top30'][0]['n_test']} fois dans le test et zéro fois dans le train, qui ne contient que « Très bien. » ou « Très bien! ».</p>
  <p>Conséquence pour le classement : la validation croisée doit grouper par texte (GroupKFold), sinon le score local surestime le score public.</p>
  <details><summary>Les 30 textes courts les plus fréquents du test</summary>
  {table(['Texte', 'Chambre', 'n test', 'n train', '% sans NRC (train)', 'valence moy.', 'arousal moy.', 'colère moy.'],
     [[t['text'], NAME.get(t['src'], t['src']), t['n_test'], t.get('n_train') or 0, pc((t.get('nohit') or 0) * 100, 0), f2(t.get('V')), f2(t.get('A')), f2(t.get('neg'))] for t in top])}
  </details>""")

# ---- Q3
mx = R['q3_max_abs_smd']; worst_s = max(mx, key=mx.get)
section(3, 'Décalage train contre test par chambre',
  f"Le plus grand décalage est au {NAME[worst_s]} : écart moyen standardisé de {f2(mx[worst_s],2)}, porté par les questions (moins de questions dans le test), un effet cohérent avec le découpage par texte.",
  f"""<p>Écart moyen standardisé (SMD) = (moyenne test moins moyenne train) divisée par l'écart-type commun, sur les 214 variables livrées.</p>
  {img('q3_shift')}
  {table(['Chambre', 'max |SMD|', 'variables avec |SMD| > 0,05'], [[NAME[s], f2(mx[s], 3), R['q3_n_above_005'][s]] for s in SRC if s in mx])}
  <details><summary>Top 15 par chambre</summary>{''.join(f'<h4>{NAME[s]}</h4>' + table(['variable', 'SMD'], [[c, f2(v, 4)] for c, v in R['q3_top15'][s]]) for s in SRC if s in R['q3_top15'])}</details>""")

# ---- Q4
prof = {str(p['fb']).lower(): p for p in R['q4_profile']}
fbc = [c for c in R['q4_fb_cells'] if c['category'] == 'chair_procedural' and c['source'] in ('assemblee', 'senat')]
sd = R['q4_proc_sd_by_source']; mu = R['q4_proc_mean_by_source']
section(4, 'Le groupe de repli constant du fichier v3',
  f"Les {pc(R['q4_fb_share'])} de lignes à constante sont exactement les tours de présidence français : {', '.join(f'{pc(c['fbshare']*100,0)} des {num(c['n'])} tours de présidence {NAME[c['source']]}' for c in fbc)}, aucun ailleurs ; or ces tours varient (écart-type de nrc_V_mean {f2(R['q4_short_sd_nrc_V_mean'],3)} dans le train).",
  f"""<p>Profil (test, variables seulement) : repli contre reste. Le détecteur de tours de procédure est celui de l'équipe (scripts/procedural/rules.py).</p>
  {table(['Groupe', 'lignes', '% sans mot NRC', '% de 3 mots ou moins', 'médiane mots', '% procédure', '% réaction', '% vidéo'],
     [[('repli v3' if k == 'true' else 'reste'), num(p['n']), pc(p['nohit']), pc(p['le3']), p['med_words'], pc(p['proc']), pc(p['reac']), pc(p['video'])] for k, p in prof.items()])}
  {img('q4_short_spread')}
  <p>Dans le train, sur {num(R['q4_short_hit_rows'])} tours de présidence français avec mots NRC : la proxy est une fonction exacte du texte (R² = {f2(R['q4_short_textmean_r2_nrc_V_mean'],2)} par texte identique) : sa dispersion vient des différences entre formules, pas d'un bruit. La constante v3 placée sur ces proxys donne une erreur quadratique moyenne de {f2(R['q4_short_const_rmse_nrc_V_mean'],3)} (valence) et {f2(R['q4_short_const_rmse_nrc_A_mean'],3)} (arousal).</p>
  {table(['Chambre', 'moyenne valence', 'écart-type valence', 'moyenne arousal', 'écart-type arousal'],
     [[NAME[s], f2(mu['nrc_V_mean'][s]), f2(sd['nrc_V_mean'][s]), f2(mu['nrc_A_mean'][s]), f2(sd['nrc_A_mean'][s])] for s in ('assemblee', 'senat') if s in sd['nrc_V_mean']])}
  <p>{pc(R['q4_fb_in_train'])} des lignes du repli ont un texte identique dans le train ({num(R['q4_fb_distinct_texts'])} textes distincts). Formules les plus fréquentes : {'; '.join(f'« {esc(k)} » ({v})' for k, v in list(R['q4_fb_top_texts'].items())[:5])}.</p>
  <p>Limite : les vraies cibles du train ne sont pas fournies, la dispersion est mesurée sur les proxys. Si les cibles suivent les proxys, une constante perd presque toute l'information de ce groupe.</p>""")

# ---- Q5
nc = R['q5_near_constant']
section(5, 'Redondance des variables et fuite de la chambre',
  f"Les 214 variables se réduisent à {R['q5_n_clusters']} groupes à |corrélation de Spearman| ≥ 0,9 ({R['q5_removable']} redondantes) ; la chambre se lit surtout entre Commons et Congress ({R['q5_eta2_en_top5'][0][0]}, êta² {f2(R['q5_eta2_en_top5'][0][1],2)}), presque pas entre Assemblée et Sénat (maximum {f2(R['q5_eta2_fr_top5'][0][1],3)}).",
  f"""
  <p>Redondance : échantillon train de 120 000 lignes. Êta² = part de la variance d'une variable expliquée par la chambre, sur {num(R['q5_eta2_rows_per_source'])} lignes par chambre (même poids pour les quatre).</p>
  {img('q5_eta2')}
  <p>Quasi constantes (une valeur dans 99 % des lignes ou plus) : {', '.join(f'{k} ({pc(v*100,2)})' for k, v in nc.items())}. {R['q5_mode_95']} variables dépassent 95 %.</p>
  {table(['Variable', 'Famille', 'êta² chambre'], [[c, f, f2(v, 3)] for c, f, v in R['q5_eta2_source_top15']])}
  <p>Entre les deux chambres françaises : {', '.join(f'{c} ({f2(v,3)})' for c, v in R['q5_eta2_fr_top5'])}. Entre Commons et Congress : {', '.join(f'{c} ({f2(v,3)})' for c, v in R['q5_eta2_en_top5'])}.</p>
  <details><summary>Groupes redondants (|ρ| ≥ 0,9)</summary><ul>{''.join(f'<li>{", ".join(g)}</li>' for g in R['q5_clusters_09'])}</ul></details>""")

# ---- Q6
def srow(rec):
    return [NAME[rec['source']], num(rec['n']), f"{f2(rec['v'])} ± {f2(rec['vci'],4)}", f"{f2(rec['a'])} ± {f2(rec['aci'],4)}", f"{f2(rec['g'],4)} ± {f2(rec['gci'],4)}"]
sa = {r['source']: r for r in R['q6_source_all']}; sf = {r['source']: r for r in R['q6_source_filtered']}
shs = dict(R['q6_short5_share'])
angry = max(sf, key=lambda s: sf[s]['g']); calm = min(sf, key=lambda s: sf[s]['g'])
section(6, 'Valence, arousal et colère par parlement, 2008-2019',
  f"Hors lignes de 5 mots ou moins et vidéos, {NAME[angry]} est la chambre la plus en colère ({f2(sf[angry]['g']*100,2)} % de mots négatifs très activés) et {NAME[calm]} la plus calme ({f2(sf[calm]['g']*100,2)} %).",
  f"""<p>Moyennes sur les lignes avec au moins un mot NRC, intervalle de confiance (IC) à 95 % = 1,96 écart-type divisé par racine de n. Colère = ctx_negative_high_arousal_fraction.</p>
  {img('q6_years')}
  <h4>Toutes lignes</h4>{table(['Chambre', 'n mesuré', 'valence', 'arousal', 'colère'], [srow(sa[s]) for s in SRC if s in sa])}
  <h4>Sans lignes de 5 mots ou moins ni vidéos</h4>{table(['Chambre', 'n mesuré', 'valence', 'arousal', 'colère'], [srow(sf[s]) for s in SRC if s in sf])}
  <p>Part des lignes de 5 mots ou moins : {', '.join(f'{NAME[s]} {pc(v)}' for s, v in shs.items())}.</p>""")

# ---- Q7
g = R['q7_grid']; by = {(r['source'], r['theme']): r for r in g}
top_theme = {s: max((r for r in g if r['source'] == s), key=lambda r: r['g'])['theme'] for s in SRC if any(r['source'] == s for r in g)}
section(7, 'Grille thème par chambre',
  f"Le thème le plus en colère est {', '.join(sorted(set(TNAME[t] for t in top_theme.values())))} selon la chambre ({'; '.join(f'{NAME[s]} : {TNAME[t]}' for s, t in top_theme.items())}).",
  f"""<p>Thème principal par mots-clés du dictionnaire des organisateurs, colonne de la langue de la chambre (français, anglais, italien). Lignes de 5 mots ou moins exclues. Part des lignes avec un thème : {', '.join(f'{NAME[s]} {pc(v)}' for s, v in R['q7_tagged_share'])}.</p>
  {img('q7_grid')}
  {table(['Thème'] + [NAME[s] for s in SRC], [[TNAME[t]] + [(f"{f2(by[(s,t)]['g']*100,2)} % (n {num(by[(s,t)]['n'])})" if (s, t) in by else '') for s in SRC] for t in TNAME])}
  <p>Cellules : colère moyenne en % et nombre de lignes mesurées.</p>""")

# ---- Q8
o = R['q8_ols']
def orow(y, s):
    return [NAME[s]] + [f"{f2(o[y][k][s][0],4)} ± {f2(o[y][k][s][1],4)}" for k in ('brut', 'longueur', 'longueur+thème+année')]
ga = o['g']; keep = [s for s in SRC if s != 'uk_commons' and s in ga['brut']]
section(8, 'Les écarts entre parlements résistent-ils aux contrôles ?',
  f"La valence plus basse des chambres françaises résiste aux contrôles (Assemblée {f2(o['v']['brut']['assemblee'][0]*100,2)} point brut, {f2(o['v']['longueur+thème+année']['assemblee'][0]*100,2)} contrôlé) ; l'écart de colère de l'Assemblée avec les Commons disparaît ({f2(o['g']['longueur+thème+année']['assemblee'][0]*100,2)} ± {f2(o['g']['longueur+thème+année']['assemblee'][1]*100,2)} point) : à longueur et thème égaux, l'Assemblée est aussi en colère que les Commons.",
  f"""<p>Moindres carrés ordinaires (MCO) sur {num(R['q8_n'])} lignes 2008-2019 avec mots NRC, effets fixes de longueur (5 classes), de thème (10 plus « aucun ») et d'année ; référence = Commons ; ± = IC 95 % robuste à l'hétéroscédasticité.</p>
  {img('q8_ols')}
  {''.join(f'<h4>{lab}</h4>' + table(['Chambre', 'brut', '+ longueur', '+ longueur, thème, année'], [orow(y, s) for s in keep]) + f"<p>R² : {', '.join(f'{k} {f2(o[y][k]['r2'],3)}' for k in o[y])}</p>" for y, lab in [('v', 'Valence'), ('a', 'Arousal'), ('g', 'Colère')])}""")

T = json.load(open(W / 'trends.json'))
did = T['did']; dk = 'juin 2022 (Assemblée sans majorité)'; d22 = did[dk]
ev = T['events']; dec = T['decomp']; trd = T['trends']
pt = lambda x, n=2: f2(x * 100, n)
def evs(lab):
    return ', '.join(f"{NAME[k.split('|')[1]]} {'+' if v['ratio'] >= 1 else ''}{f2((v['ratio']-1)*100,0)} % (± {pt(v['ci'])} pt, n {num(v['nb'])} puis {num(v['na'])})" for k, v in ev.items() if k.startswith(lab))
da = dec['assemblee|2017-2021 → 2022-2024']
defd = [x for x in R['q9_defendu'] if x[1] == 'défendu.']
ilest = [x for x in R['q9_defendu'] if x[1] == 'il est défendu.']
ps = {x[0]: x for x in R['q9_proc_share']}
tr_rank = R['q9_theme_rank']
Q9 = [
 f"<b>Colère, régime permanent ? En France, non : un changement de régime lié à une institution.</b> Pente de colère de l'Assemblée 2008-2019 : {pt(trd['assemblee|2008-2019']['g'][0])} point par décennie (± {pt(trd['assemblee|2008-2019']['g'][1])}), puis +{pt(d22['g'][0])} point (± {pt(d22['g'][1])}) contre le Sénat après juin 2022.",
 f"<b>La colère ne s'arrête pas à la frontière quand le choc est commun.</b> Covid (mars 2020), 12 mois après contre 12 mois avant : {evs('Covid')}. La crise financière de 2008 ne fait monter la colère nulle part : {evs('crise financière')}.",
 f"<b>Le ton, pas l'agenda.</b> Sur la hausse de l'Assemblée entre 2017-2021 et 2022-2024 (+{pt(da['delta'])} point), {f2(da['within']/da['delta']*100,0)} % se produit à thème constant, {f2(da['composition']/da['delta']*100,0)} % vient du changement de sujets.",
 f"<b>Les mêmes sujets fâchent partout.</b> Immigration ou international et défense sont en tête de colère dans {sum(1 for s in tr_rank if tr_rank[s][0] in ('immigration','defense'))} chambres sur 5 ({'; '.join(f'{NAME[s]} : {TNAME[t[0]]}' for s, t in tr_rank.items())}).",
 f"<b>L'IA de mesure peut fabriquer de la colère.</b> Les variables émotion sont calculées sur une traduction automatique : « Défendu. » vaut {pt(defd[0][3],0) if defd else '?'} % de mots en colère ({defd[0][2] if defd else '?'} lignes Assemblée), « Il est défendu. » vaut {pt(ilest[0][3],0) if ilest else '?'} %. Avant de dire si l'IA enflamme le débat, il faut vérifier qu'elle ne l'enflamme pas dans la mesure.",
 f"<b>Comparer des niveaux bruts, c'est comparer de la procédure.</b> Tours de procédure : Sénat {pc(ps['senat'][1])} des lignes, Camera {pc(ps['italia'][1])}, Commons {pc(ps['uk_commons'][1])}. Retirer les lignes de 5 mots ou moins fait passer la colère de l'Assemblée de {pt(sa['assemblee']['g'])} % à {pt(sf['assemblee']['g'])} %.",
]
section(9, 'Résultats surprenants, lus avec les deux questions', 'Question du sujet (Yann Algan) : la colère est-elle devenue le régime permanent de la démocratie, et l\'intelligence artificielle (IA) va-t-elle l\'attiser ou la calmer ? Question de l\'équipe : la colère politique s\'arrête-t-elle à la frontière ?', '<ol>' + ''.join(f'<li>{x}</li>' for x in Q9) + '</ol>')

# ---- top section: the two questions (built from trends.py)
def trow(s, w):
    k = f'{s}|{w}'
    if k not in trd: return None
    v = trd[k]
    return [NAME[s], w, f"{v['span'][0]}-{v['span'][1]}", num(v['n'])] + [f"{pt(v[y][0])} ± {pt(v[y][1])}" for y in 'gva']
trows = [r for s in SRC for w in ('2008-2019', 'toute la période') for r in [trow(s, w)] if r]
didrows = [[k, num(v['n']), f"{pt(v['g'][0])} ± {pt(v['g'][1])}", f"{pt(v['g_cells']['assemblee|0'])} → {pt(v['g_cells']['assemblee|1'])}", f"{pt(v['g_cells']['senat|0'])} → {pt(v['g_cells']['senat|1'])}", f"{pt(v['v'][0])} ± {pt(v['v'][1])}", f"{pt(v['a'][0])} ± {pt(v['a'][1])}"] for k, v in did.items()]
decrows = [[NAME[k.split('|')[0]], k.split('|')[1], f"{num(v['nA'])} / {num(v['nB'])}", pt(v['delta'], 3), pt(v['composition'], 3), pt(v['within'], 3)] for k, v in dec.items()]
evrows = [[k.split('|')[0], NAME[k.split('|')[1]], f"{num(v['nb'])} / {num(v['na'])}", pt(v['before']), pt(v['after']), f"{'+' if v['diff']>=0 else ''}{pt(v['diff'])} ± {pt(v['ci'])}", f2(v['ratio'], 2)] for k, v in ev.items()]
brk = T['breaks']
nsub = {s: (n, a, b) for s, n, a, b in T['n_sub']}
TOP = f'''<section id="questions"><h2>Les deux questions</h2>
<p class="finding">1. La hausse de la colère n'est pas seulement américaine, mais elle n'est pas une dérive continue : en France, c'est un saut propre à l'Assemblée après juin 2022 (+{pt(d22['g'][0])} point de mots en colère contre le Sénat, intervalle de confiance (IC) à 95 % ± {pt(d22['g'][1])}, n = {num(d22['n'])}) ; le Sénat reste plat ({pt(d22['g_cells']['senat|0'])} % puis {pt(d22['g_cells']['senat|1'])} %).</p>
<p class="finding">2. Cause : l'institution plus que l'économie ou l'agenda. Même pays, même économie, une seule chambre bouge ; les dates placebo (juin 2012, juin 2017) donnent zéro ; {f2(da['within']/da['delta']*100,0)} % de la hausse se fait à thème constant ; la crise de 2008 ne fait monter la colère dans aucune chambre, le Covid la fait monter partout (+10 à +17 %).</p>
<p><b>Limites.</b> (a) Le fichier train complet n'était pas téléchargé (arrêt à 981 Mo) : l'analyse utilise {num(R['n']['tr'])} lignes train (Assemblée et Sénat complets, Commons {num(nsub.get('uk_commons',(0,))[0])} lignes de fond, Congress {num(nsub.get('us_congress',(0,))[0])}) plus l'Italie. Les Commons et le Congress sont donc trop minces pour dire si la hausse américaine existe ici ; relancer les scripts sur le fichier complet tranchera. (b) Colère = ctx_negative_high_arousal_fraction, une proxy lexicale calculée sur une traduction automatique pour le français et l'italien, pas une cible validée. (c) Ruptures de transcription détectées : {'; '.join(f"{NAME[b['source']]} {b['year']} ({b['marker']} {f2(b['before'],3)} → {f2(b['after'],3)})" for b in brk)}. La fenêtre de juin 2022 (2020-2024) contient les ruptures Assemblée 2020 et 2021 sur les parenthèses : le résultat de juin 2022 est à confirmer en retirant le texte entre parenthèses. (d) Une différence de différences suppose des tendances parallèles ; les placebos de 2012 et 2017 le soutiennent sans le prouver.</p>
<p class="mut">Lignes de fond = ni 5 mots ou moins, ni vidéo, ni tour de procédure (détecteur de l'équipe), au moins un mot du lexique NRC (Valence Arousal Dominance du National Research Council Canada). Contrôles : classe de longueur et thème. Erreurs robustes à l'hétéroscédasticité. Unités : points de pourcentage de mots.</p>
<h4>Tendances, pas niveaux : pente par décennie</h4>{img('t1_trends')}
{table(['Chambre', 'fenêtre', 'années', 'n', 'colère', 'valence', 'arousal'], trows)}
<h4>Économie contre institutions : Assemblée contre Sénat (différence de différences, DiD)</h4>{img('t2_did')}
{table(['Coupure', 'n', 'DiD colère', 'Assemblée avant → après', 'Sénat avant → après', 'DiD valence', 'DiD arousal'], didrows)}
<p class="mut">Fenêtre : 2,5 ans avant et 2 ans après chaque coupure, contrôles longueur et thème.</p>
<h4>Sujet contre ton : décomposition de la variation de colère</h4>
{table(['Chambre', 'périodes', 'n avant / après', 'variation (pt)', 'part composition (pt)', 'part à thème constant (pt)'], decrows)}
<h4>Études d'événement, 12 mois avant et après</h4>{img('t4_events')}
{table(['Événement', 'Chambre', 'n avant / après', 'avant %', 'après %', 'écart (pt, IC 95 %)', 'ratio'], evrows)}
<p class="mut">Commons et Congress absents des événements : trop peu de lignes dans le train partiel autour des dates.</p></section>'''

CSS = """:root{--bg:#fbfaf7;--fg:#1d1d1f;--mut:#666;--line:#e3e0d8;--acc:#3c65c7}
@media (prefers-color-scheme:dark){:root{--bg:#141414;--fg:#eee;--mut:#aaa;--line:#333;--acc:#8fa8ff} img{background:#fff}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,system-ui,sans-serif;max-width:1000px;margin:0 auto;padding:24px 16px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:40px 0 6px;border-top:1px solid var(--line);padding-top:20px}h4{margin:14px 0 4px}
.finding{font-weight:600;font-size:16px;color:var(--acc)}p{margin:8px 0}.mut{color:var(--mut);font-size:13px}
img{max-width:100%;display:block;margin:10px 0}table{border-collapse:collapse;font-size:12.5px;margin:8px 0;display:block;overflow-x:auto}
td,th{border-bottom:1px solid var(--line);padding:3px 8px;text-align:left;vertical-align:top}th{font-weight:600}
details{margin:8px 0}summary{cursor:pointer;color:var(--acc)}nav a{margin-right:10px;color:var(--acc)}"""
n = R['n']
doc = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EDA v2 Hi!ckathon</title><style>{CSS}</style></head><body>
<h1>EDA v2 : discours parlementaires, Hi!ckathon 7</h1>
<p class="mut">Train {num(n['tr'])} lignes, test officiel {num(n['te'])} lignes (distributions de variables seulement, jamais de cible), Italie {num(n['it'])} lignes. Aucune cible n'est fournie : nrc_V_mean et nrc_A_mean servent de proxys de valence et d'arousal. Scripts : prep.py, tag.py, eda_v2.py, report.py.</p>
<p class="mut" style="border:1px solid var(--line);padding:8px">Version provisoire : le train complet (x_train_final.csv) n'a pas fini de se télécharger. Pour la version finale : python -I prep.py train ; python tag.py train ; EDA_TRAIN=cache/train.parquet python -I eda_v2.py ; EDA_TRAIN=cache/train.parquet python -I trends.py ; python -I report.py.</p>
<nav><a href="#questions">Les deux questions</a>{''.join(f'<a href="#q{i}">Q{i}</a>' for i in range(1, 10))}</nav>
{TOP}{''.join(S)}
</body></html>"""
(W / 'report.html').write_text(doc)
print('report.html', len(doc) // 1024, 'KB')
