"""Tension by political group, from in-data signals only (no external personal data, no re-identification).
Stage 1 (labels): every row gets a group per method, never a name.
  Italy  : group prefix "(FDI)." at the start of the row (from April 2018).
  France : a = self-declaration ("au nom du groupe X", "pour le groupe X", "le groupe X votera"),
           b = chair announcement "La parole est à M./Mme ..., pour le groupe Y." -> next substantive row of the sitting,
           c = applause stage directions inside the row, dominant group.
Stage 2 (analysis): anger (ctx_negative_high_arousal_fraction), valence, arousal by group, government vs opposition,
switches, polarisation. Same substantive rows as trends.py. Writes labels.parquet, results.json, aggregats_*.csv, fig/*.png.
Usage: python partis.py [labels] [analyse] [check]"""
import json, pathlib, random, re, sys, time
import duckdb, numpy as np, pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, '/Users/magloireguillet/Code/Democracy-AI/skills/parliament-preprocessing/notebook/lib')
from text_rules import PASSAGE, SEGMENT_SPLIT  # noqa: E402

T0 = time.time()
W = pathlib.Path('/Users/magloireguillet/Downloads/hackathon/eda-v2'); CACHE = W / 'cache'; P = W / 'partis'
P.mkdir(exist_ok=True)
con = duckdb.connect(); con.execute("SET threads=8; SET memory_limit='9GB'")

# ------------------------------------------------------------------ group names (France), canonical family codes
# long forms (case-insensitive), then short codes (case-sensitive, word bounded). Order = priority at one position.
LONG = [
    (r"union pour un mouvement populaire|rassemblement[- ]ump|rassemblement pour la r[ée]publique", 'LR'),
    (r"les r[ée]publicains|droite r[ée]publicaine", 'LR'),
    (r"socialistes? et apparent[ée]s?|socialiste, radical,? citoyen(?: et divers gauche)?|socialiste, [ée]cologiste et r[ée]publicain"
     r"|socialiste et r[ée]publicain|nouvelle gauche|socialiste", 'SOC'),
    (r"gauche d[ée]mocrate et r[ée]publicaine|communiste,? r[ée]publicain,? citoyen(?: et [ée]cologiste)?(?: [–-] kanaky)?|communiste", 'COM'),
    (r"la france insoumise", 'LFI'),
    (r"rassemblement national", 'RN'),
    (r"[ée]cologie,? d[ée]mocratie,? solidarit[ée]", 'EDS'),
    (r"[ée]cologiste(?: [–-] (?:nupes|solidarit[ée] et territoires))?", 'ECO'),
    (r"la r[ée]publique en marche|ensemble pour la r[ée]publique|renaissance"
     r"|rassemblement des d[ée]mocrates,? progressistes et ind[ée]pendants|rassemblement des d[ée]mocrates", 'REN'),
    (r"mouvement d[ée]mocrate(?: et apparent[ée]s)?|d[ée]mocrates? \(modem|les d[ée]mocrates", 'DEM'),
    (r"union centriste(?:[- ]udf)?", 'UC'),
    (r"nouveau centre|union des d[ée]mocrates et ind[ée]pendants|udi,? agir et ind[ée]pendants|udi et ind[ée]pendants|les constructifs", 'UDI'),
    (r"agir ensemble", 'AGIR'),
    (r"horizons(?: et apparent[ée]s)?", 'HOR'),
    (r"libert[ée]s,? ind[ée]pendants,? outre-mer et territoires|libert[ée]s et territoires", 'LIOT'),
    (r"radical,? r[ée]publicain,? d[ée]mocrate et progressiste", 'RRDP'),
    (r"rassemblement d[ée]mocratique,? (?:et )?social,? (?:et )?europ[ée]en", 'RDSE'),
    (r"les ind[ée]pendants(?: [–-] r[ée]publique et territoires)?", 'INDEP'),
]
SHORT = [('UMP', 'LR'), ('LR', 'LR'), ('DR', 'LR'), ('SRC', 'SOC'), ('SER', 'SOC'), ('SOC', 'SOC'), ('NG', 'SOC'),
         ('GDR', 'COM'), ('CRC', 'COM'), ('CRCE', 'COM'), ('CRC-SPG', 'COM'), ('LFI', 'LFI'), ('FI', 'LFI'), ('RN', 'RN'),
         ('LaREM', 'REN'), ('LREM', 'REN'), ('REM', 'REN'), ('RE', 'REN'), ('EPR', 'REN'), ('RDPI', 'REN'),
         ('MoDem', 'DEM'), ('MODEM', 'DEM'), ('Dem', 'DEM'), ('DEM', 'DEM'), ('UC', 'UC'), ('UDI-UC', 'UC'),
         ('NC', 'UDI'), ('UDI', 'UDI'), ('UAI', 'UDI'), ('UDI-I', 'UDI'), ('UDI-Agir', 'UDI'), ('LC', 'UDI'),
         ('AE', 'AGIR'), ('Agir', 'AGIR'), ('HOR', 'HOR'), ('LT', 'LIOT'), ('LIOT', 'LIOT'), ('RRDP', 'RRDP'),
         ('RDSE', 'RDSE'), ('LIRT', 'INDEP'), ('EDS', 'EDS'), ('ECO', 'ECO'), ('Écolo', 'ECO'), ('ÉCOLO', 'ECO'), ('GEST', 'ECO')]
GNAME = {'LR': 'LR (UMP, LR, droite)', 'SOC': 'Socialistes (SRC, SER, NG, SOC)', 'COM': 'Communistes (GDR, CRC, CRCE)',
         'LFI': 'LFI', 'RN': 'RN', 'ECO': 'Écologistes', 'REN': 'Macronistes (LREM, RE, RDPI)', 'DEM': 'MoDem (Dem)',
         'UC': 'Union centriste (Sénat)', 'UDI': 'Centre droit (NC, UDI, UAI)', 'AGIR': 'Agir ensemble', 'HOR': 'Horizons',
         'LIOT': 'LT, LIOT', 'RRDP': 'Radicaux de gauche (RRDP)', 'RDSE': 'RDSE (Sénat)', 'INDEP': 'Les Indépendants (Sénat)',
         'EDS': 'EDS', 'FDI': "Fratelli d'Italia", 'PD': 'PD', 'FI': 'Forza Italia', 'LEGA': 'Lega', 'M5S': 'M5S', 'LEU': 'LeU',
         'IV': 'Italia Viva', 'CI': 'Coraggio Italia', 'IPF': 'Insieme per il futuro', 'MISTO': 'Misto (groupe mixte)'}
_alt = '|'.join(f'(?P<L{i}>{p})' for i, (p, _) in enumerate(LONG))
_short = '|'.join(f'(?P<S{i}>{re.escape(s)})' for i, (s, _) in enumerate(sorted(SHORT, key=lambda x: -len(x[0]))))
SHORT_S = sorted(SHORT, key=lambda x: -len(x[0]))
GROUPS_RX = re.compile(rf"(?i:{_alt})|(?<![\w-])(?:{_short})(?![\w-])")
ANCHOR_RX = re.compile(rf"^\s*(?:(?:de l['’]|de la |du |des |de |l['’]|la |le )?)(?:(?i:{_alt})|(?:{_short})(?![\w-]))")


def code_of(m):
    k = m.lastgroup
    return LONG[int(k[1:])][1] if k[0] == 'L' else SHORT_S[int(k[1:])][1]


def anchored(s):
    m = ANCHOR_RX.match(s)
    return code_of(m) if m else None


SELF_RX = re.compile(r"(?:au nom (?:du|de notre) groupe|pour le groupe|au nom des (?:députés|sénateurs) du groupe"
                     r"|je m'exprime au nom du groupe|parlant au nom du groupe)\s+(.{1,90})", re.I)
VOTE_RX = re.compile(r"\b[Ll]e groupe (.{1,80}?) (?:votera|s'abstiendra|ne votera|soutiendra|s'opposera)")
CHAIR_RX = re.compile(r"La parole est à (?:M\.|Mme|MM\.|Mmes) [^,.()]{2,80}?, pour (?:le|les) groupes? (.{1,90})")
GOV_RX = re.compile(r"La parole est à (?:M\.|Mme) (?:le |la )?(?:Premier ministre|Première ministre|ministre|secrétaire d['’][ÉE]tat"
                    r"|garde des [Ss]ceaux|haut-commissaire)")
NEXT_RX = re.compile(r"la parole est à", re.I)
ANSWER_RX = re.compile(r"^\W*(?:(?:Monsieur|Madame|Mesdames|Messieurs) (?:le |la |les )?(?:député|sénat|président du groupe|présidente du groupe)"
                       r"|(?:Monsieur|Madame) [A-ZÉ][\w'-]+(?: [A-ZÉ][\w'-]+)?,)")
ADDR_RX = re.compile(r"(?:monsieur|madame) (?:le |la )?(?:député|sénateur|sénatrice)\b", re.I)
CHAIRTXT_RX = re.compile(r"je mets aux voix|^\W*(?:J'informe|Prochaine séance|Mes chers collègues, (?:je|nous) (?:vais|allons))|La séance est levée|ordre du jour", re.I)
APPL_RX = re.compile(r"applaudi", re.I)
BANCS_RX = re.compile(r"\b(?:bancs|travées)\b", re.I)
TEMPS_RX = re.compile(r"(?:minutes?|heures?|temps de parole)\s*$", re.I)


def self_decl(t):
    if 'groupe' not in t: return None
    found = set()
    for m in SELF_RX.finditer(t):
        if TEMPS_RX.search(t[max(0, m.start() - 25):m.start()]): continue  # "trente minutes pour le groupe X": time allocation
        if NEXT_RX.search(t[max(0, m.start() - 120):m.end() + 5]): continue  # chair announcement inside the row
        c = anchored(m.group(1))
        if c: found.add(c)
    for m in VOTE_RX.finditer(t):
        c = anchored(m.group(1))
        if c: found.add(c)
    return found.pop() if len(found) == 1 else ('AMBIG' if found else None)


def applause(t):
    """Scores per group from applause segments: first group named 2 points, others 1."""
    if '(' not in t: return None, 0
    sc = {}; npass = 0
    for m in PASSAGE.finditer(t):
        for seg in SEGMENT_SPLIT.split(m.group(1)):
            if not APPL_RX.search(seg) or not BANCS_RX.search(seg): continue
            codes = [code_of(g) for g in GROUPS_RX.finditer(seg[BANCS_RX.search(seg).start():])]
            if not codes: continue
            npass += 1
            for i, c in enumerate(dict.fromkeys(codes)):
                sc[c] = sc.get(c, 0) + (2 if i == 0 else 1)
    if not sc: return None, 0
    r = sorted(sc.items(), key=lambda x: -x[1])
    if len(r) == 1 or r[0][1] >= 2 * r[1][1]: return r[0][0], npass
    return 'AMBIG', npass


IT_RX = re.compile(r"^\(([^()a-z]{1,40})\)\.")


def it_group(raw):
    g = raw.strip().upper()
    if g.startswith('MISTO') or g.startswith('M-'): return 'MISTO'
    if g.startswith('LEU'): return 'LEU'
    if g.startswith('IV'): return 'IV'
    if g == 'PDL': return None
    return g if g in {'FDI', 'PD', 'FI', 'LEGA', 'M5S', 'CI', 'IPF'} else None


def labels():
    fr = con.execute(f"""SELECT p.id, try_cast(p.id AS BIGINT) AS idn, p.source, p.date, p.year, p.n_words, p.clean_text, t.category
        FROM '{CACHE}/train.parquet' p JOIN '{CACHE}/train_tags.parquet' t USING (id) WHERE p.source IN ('assemblee','senat')""").df()
    fr = fr.sort_values(['source', 'idn']).reset_index(drop=True)
    print('fr loaded', len(fr), time.time() - T0)
    txt = fr.clean_text.fillna('')
    fr['self'] = [self_decl(t) for t in txt]
    ap = [applause(t) for t in txt]
    fr['appl'] = [a for a, _ in ap]; fr['appl_n'] = [n for _, n in ap]
    # chair announcements -> next row(s) of the same sitting day in id order
    chair = [None] * len(fr)
    for i, t in enumerate(txt):
        if 'La parole est à' not in t: continue
        ms = list(CHAIR_RX.finditer(t)); g = GOV_RX.search(t)
        last_grp = ms[-1] if ms else None
        if last_grp and (not g or g.start() < last_grp.start()):
            c = anchored(last_grp.group(1)); chair[i] = c or None
        elif g:
            chair[i] = 'GOV'
    fr['chair_here'] = chair
    tgt = [None] * len(fr); gap = [None] * len(fr); src_idx = [None] * len(fr)
    S, D, NW, CAT, IDN = fr.source.values, fr.date.values, fr.n_words.values, fr.category.values, fr.idn.values
    for i, c in enumerate(chair):
        if c is None: continue
        for k in range(1, 6):
            j = i + k
            if j >= len(fr) or S[j] != S[i] or D[j] != D[i]: break
            if 'La parole est à' in txt[j]: break  # next announced speaker: the announced speech is not in this split
            if c != "GOV" and ANSWER_RX.match(txt[j]): break
            if c != "GOV" and ADDR_RX.search(txt[j][:200]): break  # addresses a member by title: an answer
            if CHAIRTXT_RX.search(txt[j][:300]): continue  # chair text the detector missed  # "Monsieur le député, ...": a government answer, announcement missing
            if NW[j] >= 30 and CAT[j] == 'substantive':
                tgt[j] = c; gap[j] = int(IDN[j] - IDN[i]); src_idx[j] = int(IDN[i]); break
    fr['chair'] = tgt; fr['chair_gap'] = gap; fr['chair_src'] = src_idx
    out = fr.drop(columns=['clean_text'])
    it = con.execute(f"SELECT id, date, year, clean_text FROM '{CACHE}/italy.parquet'").df()
    m = it.clean_text.fillna('').str.extract(IT_RX)[0]
    it['it_raw'] = m; it['it'] = [it_group(x) if isinstance(x, str) else None for x in m]
    it[['id', 'it_raw', 'it']].to_parquet(P / 'labels_it.parquet')
    out.to_parquet(P / 'labels_fr.parquet')
    print('labels done', time.time() - T0)


def check(seed=7):
    """Print 20 random examples per method for manual reading (local console only, never written to deliverables)."""
    rnd = random.Random(seed)
    lab = pd.read_parquet(P / 'labels_fr.parquet')
    txt = con.execute(f"SELECT id, clean_text FROM '{CACHE}/train.parquet' WHERE source IN ('assemblee','senat')").df().set_index('id').clean_text
    for col in ('self', 'appl'):
        ids = lab[lab[col].notna() & (lab[col] != 'AMBIG')].id.tolist()
        print(f'\n######## {col}')
        for i in rnd.sample(ids, 20):
            r = lab.set_index('id').loc[i]
            t = txt[i]
            if col == 'self':
                m = SELF_RX.search(t) or VOTE_RX.search(t); s = max(0, (m.start() if m else 0) - 60); snip = t[s:s + 200]
            else:
                ps = [p.group(0) for p in PASSAGE.finditer(t) if APPL_RX.search(p.group(0))]; snip = ' | '.join(ps)[:300]
            print(f'[{r.source} {r.date} {col}={r[col]}] {snip}')
    print('\n######## chair')
    sub = lab[lab.chair.notna() & (lab.chair != 'GOV')]
    by = lab.set_index('idn')
    for _, r in sub.sample(20, random_state=seed).iterrows():
        a = txt[str(int(r.chair_src))]
        print(f"[{r.source} {r.date} chair={r.chair} gap={r.chair_gap} self={r['self']} appl={r.appl}]\n  ANN: {a[-160:]}\n  ROW: {txt[r.id][:260]}")



# ------------------------------------------------------------------ government vs opposition (public, non-personal facts)
# (chamber, group) -> list of (start, end, side). Dates: start of legislature (Assemblée) or of government (Sénat, Camera).
G, O = 'gouvernement', 'opposition'
SIDES = []
def side(ch, grp, a, b, sd): SIDES.append((ch, grp, a, b, sd))
for g_, sd in [('LR', G), ('UDI', G), ('SOC', O), ('COM', O)]: side('assemblee', g_, '2007-06-20', '2012-06-20', sd)
for g_, sd in [('SOC', G), ('RRDP', G), ('LR', O), ('UDI', O), ('COM', O)]: side('assemblee', g_, '2012-06-20', '2017-06-20', sd)
side('assemblee', 'ECO', '2012-06-20', '2014-04-02', G)
for g_, sd in [('REN', G), ('DEM', G), ('AGIR', G), ('LR', O), ('SOC', O), ('LFI', O), ('COM', O), ('UDI', O), ('LIOT', O)]:
    side('assemblee', g_, '2017-06-20', '2022-06-22', sd)
for g_, sd in [('REN', G), ('DEM', G), ('HOR', G), ('RN', O), ('LFI', O), ('LR', O), ('SOC', O), ('ECO', O), ('COM', O), ('LIOT', O)]:
    side('assemblee', g_, '2022-06-22', '2024-06-10', sd)
for g_, sd in [('LR', G), ('UC', G), ('SOC', O), ('COM', O)]: side('senat', g_, '1996-01-01', '1997-06-02', sd)
for g_, sd in [('SOC', G), ('COM', G), ('LR', O), ('UC', O)]: side('senat', g_, '1997-06-02', '2002-05-06', sd)
for g_, sd in [('LR', G), ('UC', G), ('SOC', O), ('COM', O)]: side('senat', g_, '2002-05-06', '2012-05-15', sd)
for g_, sd in [('SOC', G), ('LR', O), ('UC', O), ('COM', O)]: side('senat', g_, '2012-05-15', '2017-05-15', sd)
side('senat', 'ECO', '2012-05-15', '2014-04-02', G)
for g_, sd in [('REN', G), ('SOC', O), ('COM', O), ('ECO', O), ('LR', O)]: side('senat', g_, '2017-05-15', '2024-09-21', sd)
for g_, sd in [('LR', G), ('UC', G), ('REN', G), ('INDEP', G), ('SOC', O), ('COM', O), ('ECO', O)]: side('senat', g_, '2024-09-21', '2025-09-08', sd)
for g_, sd in [('M5S', G), ('LEGA', G), ('PD', O), ('FI', O), ('FDI', O), ('LEU', O)]: side('italia', g_, '2018-06-01', '2019-09-05', sd)
for g_, sd in [('M5S', G), ('PD', G), ('LEU', G), ('LEGA', O), ('FI', O), ('FDI', O)]: side('italia', g_, '2019-09-05', '2021-02-13', sd)
side('italia', 'IV', '2019-09-18', '2021-01-13', G)
for g_ in ['M5S', 'PD', 'LEGA', 'FI', 'IV', 'LEU', 'CI', 'IPF']: side('italia', g_, '2021-02-13', '2022-07-20', G)
side('italia', 'FDI', '2021-02-13', '2022-07-20', O)
SOURCES = {
    'Assemblée 2007-2012 (UMP, NC majorité; SRC, GDR opposition)': 'https://fr.wikipedia.org/wiki/XIIIe_l%C3%A9gislature_de_la_Cinqui%C3%A8me_R%C3%A9publique_fran%C3%A7aise',
    'Assemblée 2012-2017 (SRC/SER, RRDP majorité; UMP/LR, UDI, GDR opposition; écologistes au gouvernement jusqu\'en avril 2014)': 'https://fr.wikipedia.org/wiki/XIVe_l%C3%A9gislature_de_la_Cinqui%C3%A8me_R%C3%A9publique_fran%C3%A7aise',
    'Assemblée 2017-2022 (LREM majoritaire, MoDem et Agir ensemble minoritaires de la majorité; LR, SOC, UDI, LT, LFI, GDR opposition)': 'https://fr.wikipedia.org/wiki/XVe_l%C3%A9gislature_de_la_Cinqui%C3%A8me_R%C3%A9publique_fran%C3%A7aise',
    'Assemblée 2022-2024 (RE majoritaire, Dem et HOR minoritaires de la majorité; RN, LFI, LR, SOC, GDR, LIOT, Écologistes opposition)': 'https://fr.wikipedia.org/wiki/XVIe_l%C3%A9gislature_de_la_Cinqui%C3%A8me_R%C3%A9publique_fran%C3%A7aise',
    'Italie, gouvernement Conte I (1er juin 2018, M5S et Lega)': 'https://it.wikipedia.org/wiki/Governo_Conte_I',
    'Italie, gouvernement Conte II (5 septembre 2019, M5S, PD, LeU; Italia Viva jusqu\'au 13 janvier 2021)': 'https://it.wikipedia.org/wiki/Governo_Conte_II',
    'Italie, gouvernement Draghi (13 février 2021; FdI seul grand groupe d\'opposition; crise du 20-21 juillet 2022)': 'https://it.wikipedia.org/wiki/Governo_Draghi',
    'Sénat: dates des gouvernements Juppé, Jospin, Raffarin, Ayrault, Philippe, Barnier, chute Bayrou 8 septembre 2025': 'https://fr.wikipedia.org/wiki/Liste_des_gouvernements_de_la_France',
}
CH = {'assemblee': 'Assemblée nationale', 'senat': 'Sénat', 'italia': 'Camera dei deputati'}
EVENTS = [  # (chamber, label, cut, pre start, post end)
    ('assemblee', 'France, juin 2012: la gauche prend la majorité', '2012-06-20', '2010-06-20', '2014-06-20'),
    ('assemblee', 'France, juin 2017: LREM prend la majorité, le PS passe dans l\'opposition', '2017-06-20', '2012-06-20', '2022-06-22'),
    ('assemblee', 'France, juin 2022: majorité relative', '2022-06-22', '2017-06-20', '2024-06-10'),
    ('senat', 'Sénat, mai 2012: gouvernement de gauche', '2012-05-15', '2007-05-15', '2017-05-15'),
    ('senat', 'Sénat, mai 2017: gouvernement Philippe', '2017-05-15', '2012-05-15', '2024-09-21'),
    ('italia', 'Italie, septembre 2019: Conte II (M5S et PD), la Lega passe dans l\'opposition', '2019-09-05', '2018-06-01', '2021-02-13'),
    ('italia', 'Italie, février 2021: Draghi, Lega et FI entrent au gouvernement', '2021-02-13', '2019-09-05', '2022-07-20'),
]


def ci(x):
    x = np.asarray(x, float); n = len(x)
    return (float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(n)) if n > 1 else float('nan'), n)


def opp_effect(d, fe='grp', period='year'):
    """Within-group effect of being in opposition: adj ~ opp + C(group) + C(period), SE clustered by sitting day."""
    d = d[d.side.notna()].copy(); d['opp'] = (d.side == O).astype(int)
    if d.opp.nunique() < 2 or d[fe].nunique() < 2: return None
    sw = d.groupby(fe).opp.nunique(); nsw = int((sw > 1).sum())
    if fe == 'grp' and nsw == 0: return None
    m = smf.ols(f'adj ~ opp + C({fe}) + C({period})', d).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d.date)[0]})
    return {'effet_opp': float(m.params['opp'] * 100), 'ic': float(m.bse['opp'] * 196), 'n': int(len(d)), 'groupes_qui_changent': nsw}


def analyse():
    lf = pd.read_parquet(P / 'labels_fr.parquet'); li = pd.read_parquet(P / 'labels_it.parquet')
    con.register('lf', lf); con.register('li', li)
    SUBW = """n_words > 5 AND NOT is_video AND category NOT IN ('chair_procedural','formula_opinion','placeholder')
              AND nrc_hit_count_log > 0 AND year IS NOT NULL"""
    LB = """CASE WHEN p.n_words<=10 THEN '6-10' WHEN p.n_words<=30 THEN '11-30' WHEN p.n_words<=100 THEN '31-100' ELSE '100+' END"""
    COLS = f"""p.id, p.source, p.date, p.year, p.n_words, {LB} AS lenbin, t.theme, t.category, p.nrc_hit_count_log, p.is_video,
        p.ctx_negative_high_arousal_fraction AS g, p.nrc_V_mean AS v, p.nrc_A_mean AS a,
        (p.parenthesis_density > 0 OR p.native_bracketed_stage_density > 0) AS has_paren,
        regexp_matches(p.clean_text, '(?i)[(\[][^()\[\]]{{0,300}}(protestations|exclamations|huées|interruptions|murmures|proteste|commenti|interruzion|apostrofi)') AS hostile"""
    d = con.execute(f"""
        SELECT * FROM (SELECT {COLS}, l.self, l.appl, l.chair, l.chair_gap, NULL AS it,
            regexp_matches(left(p.clean_text, 200), '(?i)(monsieur|madame) (le |la )?(député|sénateur|sénatrice)') AS answer
          FROM '{CACHE}/train.parquet' p JOIN '{CACHE}/train_tags.parquet' t USING (id) JOIN lf l USING (id)
          WHERE p.source IN ('assemblee','senat')
        UNION ALL SELECT {COLS}, NULL, NULL, NULL, NULL, l.it, FALSE
          FROM '{CACHE}/italy.parquet' p JOIN '{CACHE}/italy_tags.parquet' t USING (id) JOIN li l USING (id)) WHERE {SUBW}""").df()
    print('rows', len(d), time.time() - T0)
    # anger adjusted for length bin and theme (cell means within chamber), in the same units
    cm = d.groupby(['source', 'lenbin', 'theme']).g.transform('mean'); sm = d.groupby('source').g.transform('mean')
    d['adj'] = d.g - cm + sm
    ok = lambda s: s.where(~s.isin(['AMBIG', 'GOV']) & s.notna())
    d['m_self'] = ok(d.self)
    d['m_appl'] = ok(d.appl).where(~d.answer & d.chair.ne('GOV'))
    d['m_chair'] = ok(d.chair)
    d['grp'] = d.m_self.fillna(d.m_appl).where(d.source != 'italia', d.it)  # main label: self > applause (chair kept apart)
    d['method'] = np.select([d.source == 'italia', d.m_self.notna(), d.m_appl.notna()], ['prefixe', 'auto', 'applaudissements'], None)
    d.loc[d.grp.isna(), 'method'] = None
    # side
    sd = pd.DataFrame(SIDES, columns=['source', 'g2', 'a', 'b', 'side'])
    con.register('sd', sd); con.register('dd', d[['id', 'source', 'date']].assign(grp=d.grp))
    side_map = con.execute("SELECT dd.id, sd.side FROM dd JOIN sd ON dd.source=sd.source AND dd.grp=sd.g2 AND dd.date>=sd.a AND dd.date<sd.b").df()
    d = d.merge(side_map, on='id', how='left')
    R = {'definitions': {
        'colère': 'ctx_negative_high_arousal_fraction, part des mots à valence négative et arousal élevé (lexique NRC fourni), en % des mots',
        'colère ajustée': 'colère moins la moyenne de la cellule (classe de longueur x thème) de la même chambre, plus la moyenne de la chambre',
        'lignes': 'lignes substantielles comme trends.py: plus de 5 mots, pas vidéo, pas procédurales (détecteur de l\'équipe), au moins un mot NRC',
        'label principal': 'France: auto-déclaration, sinon applaudissements dominants; Italie: groupe entre parenthèses en tête de ligne',
        'IC': 'intervalle de confiance à 95 %, 1,96 erreur type; erreurs types groupées par jour de séance dans les régressions'}}
    # ---------------- coverage
    cov = []
    for (s, y), x in d.groupby(['source', 'year']):
        row = {'chambre': s, 'annee': int(y), 'n_lignes': len(x)}
        if s == 'italia': row['prefixe'] = int(x.it.notna().sum())
        else:
            row.update({'auto': int(x.m_self.notna().sum()), 'annonce': int(x.m_chair.notna().sum()), 'applaudissements': int(x.m_appl.notna().sum())})
        row['label_principal'] = int(x.grp.notna().sum()); row['part_label'] = round(row['label_principal'] / len(x), 4)
        cov.append(row)
    R['couverture_par_annee'] = cov
    tot = {}
    for s, x in d.groupby('source'):
        cols = ['it'] if s == 'italia' else ['m_self', 'm_chair', 'm_appl']
        tot[s] = {'n_lignes': len(x), **{c: int(x[c].notna().sum()) for c in cols}, 'label_principal': int(x.grp.notna().sum()),
                  'annees_par_methode': {c: [int(x[x[c].notna()].year.min()), int(x[x[c].notna()].year.max())] if x[c].notna().any() else None for c in cols}}
    R['couverture_totale'] = tot
    # applause rows: share of labelled rows per year 2007-2024 (Assemblée)
    # ---------------- agreement between French methods
    ag = {}
    for a_, b_ in [('m_self', 'm_appl'), ('m_self', 'm_chair'), ('m_chair', 'm_appl')]:
        x = d[d[a_].notna() & d[b_].notna()]
        fam = lambda s: s.map(lambda g_: {'UDI': 'LR', 'UC': 'LR', 'RRDP': 'SOC'}.get(g_, g_))
        ag[f'{a_[2:]} vs {b_[2:]}'] = {'n': len(x), 'accord_groupe': round(float((x[a_] == x[b_]).mean()), 3) if len(x) else None,
                                      'accord_bloc': round(float((fam(x[a_]) == fam(x[b_])).mean()), 3) if len(x) else None}
    x = d[d.m_chair.notna() & d.m_appl.notna()]
    ag['annonce vs applaudissements, par écart de lignes'] = {str(int(k)): round(float(v), 3) for k, v in (x.m_chair == x.m_appl).groupby(x.chair_gap).mean().items()}
    R['accord_methodes'] = ag
    R['verification_manuelle'] = {
        'auto-déclaration': '20 sur 20 correctes au second tirage (graine 11) après exclusion des annonces du président dans la ligne; 17 sur 20 au premier tirage, les 3 erreurs étaient des annonces du président',
        'annonce du président': '15 sur 20 au premier tirage et 15 sur 20 au second: les erreurs sont des réponses de ministres, des lignes de présidence et une intervention d\'un autre groupe, car la ligne annoncée manque souvent dans le train (échantillon d\'environ 70 %)',
        'applaudissements': '20 sur 20 directives correctement lues (groupe applaudissant bien extrait); justesse du locuteur mesurée par l\'accord avec l\'auto-déclaration',
        'Italie': 'préfixe lu sur 20 lignes: groupe du député qui parle, pas de nom'}
    # ---------------- tables by group: per chamber overall, per legislature/period, per year
    def agg(x):
        gm, gc, n = ci(x.g * 100); am, ac, _ = ci(x.adj * 100); vm, vc, _ = ci(x.v); aa, aac, _ = ci(x.a)
        return {'n': n, 'colere': round(gm, 3), 'colere_ic': round(gc, 3), 'colere_aj': round(am, 3), 'colere_aj_ic': round(ac, 3),
                'valence': round(vm, 4), 'valence_ic': round(vc, 4), 'arousal': round(aa, 4), 'arousal_ic': round(aac, 4)}
    lab = d[d.grp.notna()].copy()
    R['par_groupe'] = {s: {g_: agg(x) for g_, x in xs.groupby('grp') if len(x) >= 30} for s, xs in lab.groupby('source')}
    R['par_groupe_et_methode'] = {}
    for s, xs in d[d.source != 'italia'].groupby('source'):
        out = {}
        for mcol in ('m_self', 'm_appl', 'm_chair'):
            out[mcol[2:]] = {g_: agg(x) for g_, x in xs[xs[mcol].notna()].groupby(mcol) if len(x) >= 30}
        R['par_groupe_et_methode'][s] = out
    # stage-direction-free rows, self-declarations only (robustness)
    R['auto_sans_parentheses'] = {s: {g_: agg(x) for g_, x in xs[xs.m_self.notna() & ~xs.has_paren].groupby('m_self') if len(x) >= 30}
                                  for s, xs in d[d.source != 'italia'].groupby('source')}
    def period(r):
        if r.source == 'assemblee':
            return '2007-2012' if r.date < '2012-06-20' else '2012-2017' if r.date < '2017-06-20' else '2017-2022' if r.date < '2022-06-22' else '2022-2024'
        if r.source == 'senat':
            return 'avant 2002' if r.date < '2002-05-06' else '2002-2012' if r.date < '2012-05-15' else '2012-2017' if r.date < '2017-05-15' else '2017-2024' if r.date < '2024-09-21' else '2024-2026'
        return 'avant Conte I' if r.date < '2018-06-01' else 'Conte I' if r.date < '2019-09-05' else 'Conte II' if r.date < '2021-02-13' else 'Draghi' if r.date < '2022-07-20' else 'affaires courantes'
    lab['periode'] = [period(r) for r in lab[['source', 'date']].itertuples()]
    R['par_groupe_et_periode'] = {s: {f'{p_}|{g_}': {**agg(x), 'camp': x.side.mode().iat[0] if x.side.notna().any() else None}
                                      for (p_, g_), x in xs.groupby(['periode', 'grp']) if len(x) >= 30} for s, xs in lab.groupby('source')}
    # ---------------- government vs opposition: per year, overall, within-group
    gs = lab[lab.side.notna()]
    R['camp_par_annee'] = {s: {f'{int(y)}|{c}': agg(x) for (y, c), x in xs.groupby(['year', 'side']) if len(x) >= 30} for s, xs in gs.groupby('source')}
    R['camp_global'] = {s: {c: agg(x) for c, x in xs.groupby('side')} for s, xs in gs.groupby('source')}
    R['effet_opposition_entre_groupes'] = {s: opp_effect(xs, fe='year', period='lenbin') for s, xs in gs.groupby('source')}
    R['effet_opposition_intra_groupe'] = {s: opp_effect(xs) for s, xs in gs.groupby('source')}
    R['effet_opposition_intra_groupe_par_methode'] = {f'{s}|{m}': opp_effect(xs[xs.method == m]) for (s, m), xs in gs.groupby(['source', 'method'])}
    # ---------------- switches
    sw = []
    for s, lbl, cut, a0, b1 in EVENTS:
        x = lab[(lab.source == s) & (lab.date >= a0) & (lab.date < b1)].copy(); x['post'] = (x.date >= cut).astype(int)
        rows = []
        for g_, y in x.groupby('grp'):
            pre, post = y[y.post == 0], y[y.post == 1]
            if min(len(pre), len(post)) < (30 if s == 'italia' else 20): continue
            (m0, c0, n0), (m1, c1, n1) = ci(pre.adj * 100), ci(post.adj * 100)
            s0 = pre.side.mode().iat[0] if pre.side.notna().any() else None; s1 = post.side.mode().iat[0] if post.side.notna().any() else None
            rows.append({'groupe': g_, 'avant': round(m0, 3), 'avant_ic': round(c0, 3), 'n_avant': n0, 'apres': round(m1, 3), 'apres_ic': round(c1, 3),
                         'n_apres': n1, 'camp_avant': s0, 'camp_apres': s1, 'ecart': round(m1 - m0, 3), 'ecart_ic': round(float(np.hypot(c0, c1)), 3),
                         'methodes_avant': pre.method.value_counts().to_dict(), 'methodes_apres': post.method.value_counts().to_dict()})
        x['year2'] = x.post
        eff = opp_effect(x[x.grp.isin([r['groupe'] for r in rows])], period='year2')
        sw.append({'chambre': s, 'evenement': lbl, 'date': cut, 'groupes': rows, 'effet_opposition_did': eff})
    R['changements'] = sw
    # ---------------- polarisation: max - min of group adjusted anger per chamber-year, parametric bootstrap
    rng = np.random.default_rng(0); pol = []
    for (s, y), xs in lab.groupby(['source', 'year']):
        st = xs[xs.grp != 'MISTO'].groupby('grp').adj.agg(['mean', 'std', 'size']); st = st[st['size'] >= (50 if s == 'italia' else 30)]
        if len(st) < 3: continue
        se = st['std'] / np.sqrt(st['size']); draws = rng.normal(st['mean'].values, se.values, size=(2000, len(st))) * 100
        gap = draws.max(1) - draws.min(1); obs = float((st['mean'].max() - st['mean'].min()) * 100)
        null = rng.normal(st['mean'].mean(), se.values, size=(2000, len(st))) * 100; nb = float(np.mean(null.max(1) - null.min(1)))
        pol.append({'chambre': s, 'annee': int(y), 'n_groupes': len(st), 'ecart_max_min': round(obs, 3), 'ic_bas': round(float(np.percentile(gap, 2.5)), 3),
                    'ic_haut': round(float(np.percentile(gap, 97.5)), 3), 'ecart_du_au_hasard': round(nb, 3),
                    'plus_en_colere': st['mean'].idxmax(), 'plus_calme': st['mean'].idxmin()})
    R['polarisation'] = pol
    gap_rows = []
    for (s, y), xs in gs.groupby(['source', 'year']):
        o_, g__ = xs[xs.side == O].adj * 100, xs[xs.side == G].adj * 100
        if min(len(o_), len(g__)) >= (30 if s == 'italia' else 20):
            (mo, co, no), (mg, cg, ng) = ci(o_), ci(g__)
            gap_rows.append({'chambre': s, 'annee': int(y), 'ecart_opp_moins_gouv': round(mo - mg, 3), 'ic': round(float(np.hypot(co, cg)), 3), 'n_opp': no, 'n_gouv': ng})
    R['ecart_camps_par_annee'] = gap_rows
    # robustness: rows without hostile reactions (protests, exclamations...) in the transcript, which add NRC words not said by the speaker
    calm = lab[~lab.hostile]
    R['part_lignes_avec_reactions_hostiles'] = {f'{s}|{c}': round(float(x.hostile.mean()), 3) for (s, c), x in gs.groupby(['source', 'side'])}
    R['robustesse_sans_reactions_hostiles'] = {
        'camp_global': {s: {c: agg(x) for c, x in xs.groupby('side')} for s, xs in calm[calm.side.notna()].groupby('source')},
        'effet_opposition_intra_groupe': {s: opp_effect(xs) for s, xs in calm[calm.side.notna()].groupby('source')}}
    rb = []
    for s, lbl, cut, a0, b1 in EVENTS[:1] + EVENTS[3:4]:
        x = calm[(calm.source == s) & (calm.date >= a0) & (calm.date < b1)].copy(); x['post'] = (x.date >= cut).astype(int)
        for g_, y in x.groupby('grp'):
            pre, post = y[y.post == 0], y[y.post == 1]
            if min(len(pre), len(post)) < 20: continue
            (m0, c0, n0), (m1, c1, n1) = ci(pre.adj * 100), ci(post.adj * 100)
            rb.append({'evenement': lbl, 'groupe': g_, 'avant': round(m0, 3), 'apres': round(m1, 3), 'ecart': round(m1 - m0, 3), 'ecart_ic': round(float(np.hypot(c0, c1)), 3), 'n_avant': n0, 'n_apres': n1})
    R['robustesse_sans_reactions_hostiles']['changements'] = rb
    R['sources_camps'] = SOURCES
    R['regles_camps'] = [dict(zip(['chambre', 'groupe', 'debut', 'fin', 'camp'], r)) for r in SIDES]
    R['groupes_noms'] = GNAME
    # ---------------- CSV for the website: group x year x chamber, and camp x year x chamber
    out = []
    for (s, y, g_), x in lab.groupby(['source', 'year', 'grp']):
        if len(x) < 20: continue
        a_ = agg(x)
        out.append({'chambre': CH[s], 'annee': int(y), 'niveau': 'groupe', 'groupe': g_, 'groupe_nom': GNAME.get(g_, g_),
                    'camp': x.side.mode().iat[0] if x.side.notna().any() else '', 'methodes': '+'.join(sorted(x.method.unique())), **a_,
                    'fiable': 'oui' if a_['n'] >= 100 else 'faible effectif'})
    for (s, y, c), x in gs.groupby(['source', 'year', 'side']):
        if len(x) < 20: continue
        a_ = agg(x)
        out.append({'chambre': CH[s], 'annee': int(y), 'niveau': 'camp', 'groupe': c, 'groupe_nom': c, 'camp': c,
                    'methodes': '+'.join(sorted(x.method.unique())), **a_, 'fiable': 'oui' if a_['n'] >= 100 else 'faible effectif'})
    pd.DataFrame(out).sort_values(['chambre', 'niveau', 'groupe', 'annee']).to_csv(P / 'aggregats_groupe_annee_chambre.csv', index=False)
    json.dump(R, open(P / 'results.json', 'w'), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    d[['id', 'source', 'date', 'year', 'grp', 'method', 'side', 'm_chair', 'g', 'adj', 'v', 'a']].to_parquet(P / 'rows_labelled.parquet')
    print('analyse done', time.time() - T0)



GFULL = {'LR': "Union pour un mouvement populaire (UMP), puis Les Républicains (LR)", 'SOC': "groupe socialiste: socialiste, radical, citoyen et divers gauche (SRC), Nouvelle Gauche (NG), Socialistes et apparentés (SOC); au Sénat groupe socialiste",
         'COM': "Gauche démocrate et républicaine (GDR) à l'Assemblée; communiste républicain citoyen (CRC, puis CRCE) au Sénat",
         'LFI': "La France insoumise (LFI)", 'RN': "Rassemblement national (RN)", 'ECO': "groupe écologiste (2012-2016, puis 2022-2024; au Sénat Écologiste, solidarité et territoires)",
         'REN': "La République en marche (LREM), puis Renaissance (RE); au Sénat Rassemblement des démocrates, progressistes et indépendants (RDPI)",
         'DEM': "Mouvement démocrate (MoDem), puis Démocrate (Dem)", 'UDI': "Nouveau Centre (NC), puis Union des démocrates et indépendants (UDI), puis UDI, Agir et indépendants (UAI)",
         'UC': "Union centriste (UC), Sénat", 'AGIR': "Agir ensemble", 'HOR': "Horizons et apparentés (HOR)", 'LIOT': "Libertés et territoires (LT), puis Libertés, indépendants, outre-mer et territoires (LIOT)",
         'RRDP': "radical, républicain, démocrate et progressiste (RRDP)", 'RDSE': "Rassemblement démocratique et social européen (RDSE), Sénat", 'INDEP': "Les Indépendants, République et territoires, Sénat",
         'FDI': "Fratelli d'Italia (FdI)", 'PD': "Partito democratico (PD)", 'FI': "Forza Italia (FI)", 'LEGA': "Lega", 'M5S': "Movimento 5 Stelle (M5S)", 'LEU': "Liberi e Uguali (LeU)",
         'IV': "Italia Viva (IV)", 'CI': "Coraggio Italia (CI)", 'IPF': "Insieme per il futuro (IPF)", 'MISTO': "groupe mixte (Misto), plusieurs composantes"}
SHORTN = {'LR': 'UMP/LR', 'SOC': 'Socialistes', 'COM': 'GDR/CRC', 'REN': 'LREM/RE', 'DEM': 'MoDem', 'UDI': 'NC/UDI', 'LEGA': 'Lega', 'LEU': 'LeU', 'FDI': 'FdI', 'MISTO': 'Misto',
          'ECO': 'Écologistes', 'RRDP': 'RRDP', 'UC': 'UC', 'RDSE': 'RDSE', 'LIOT': 'LT/LIOT', 'INDEP': 'Indépendants'}
sn = lambda g: SHORTN.get(g, g)


def report():
    R = json.load(open(P / 'results.json')); A = pd.read_csv(P / 'aggregats_groupe_annee_chambre.csv')
    f = lambda x, k=2: f"{x:.{k}f}".replace('.', ',')
    eo = R['effet_opposition_intra_groupe']; rb = R['robustesse_sans_reactions_hostiles']['effet_opposition_intra_groupe']
    cg = R['camp_global']; cov = R['couverture_totale']; ag = R['accord_methodes']
    D = {}
    # chart 1: camps per chamber
    D['camps'] = [{'label': f"{CH[s]}, {c}", 'y': v['colere_aj'], 'lo': v['colere_aj'] - v['colere_aj_ic'], 'hi': v['colere_aj'] + v['colere_aj_ic'], 'n': v['n'],
                   'c': 1 if c == G else 2} for s in ('assemblee', 'senat', 'italia') for c, v in cg[s].items()]
    # chart 2/3: group x period, colored by camp
    def per(s, order):
        rows = []
        for k, v in R['par_groupe_et_periode'][s].items():
            p_, g_ = k.split('|')
            if p_ not in order or g_ == 'MISTO': continue
            rows.append({'label': f"{p_} · {sn(g_)}", 'y': v['colere_aj'], 'lo': v['colere_aj'] - v['colere_aj_ic'], 'hi': v['colere_aj'] + v['colere_aj_ic'],
                         'n': v['n'], 'c': 1 if v['camp'] == G else 2 if v['camp'] == O else 0, 'o': (order.index(p_), g_)})
        return [{k: v for k, v in r.items() if k != 'o'} for r in sorted(rows, key=lambda r: r['o'])]
    D['fr_per'] = per('assemblee', ['2007-2012', '2012-2017', '2017-2022', '2022-2024'])
    D['it_per'] = per('italia', ['Conte I', 'Conte II', 'Draghi'])
    # chart 4: Italy yearly by group
    IT = ['FDI', 'PD', 'FI', 'LEGA', 'M5S', 'LEU', 'IV']
    x = A[(A.chambre == CH['italia']) & (A.niveau == 'groupe')]
    D['it_year'] = [{'name': sn(g_), 'slot': i + 1, 'pts': [{'x': int(r.annee), 'y': r.colere_aj, 'lo': r.colere_aj - r.colere_aj_ic, 'hi': r.colere_aj + r.colere_aj_ic, 'n': int(r.n), 'camp': r.camp if isinstance(r.camp, str) else ''}
                     for r in x[x.groupe == g_].sort_values('annee').itertuples()]} for i, g_ in enumerate(IT)]
    # chart 5: opposition minus government per year
    D['gap'] = [{'name': CH[s], 'slot': 1 if s == 'assemblee' else 3, 'pts': [{'x': r['annee'], 'y': r['ecart_opp_moins_gouv'], 'lo': r['ecart_opp_moins_gouv'] - r['ic'], 'hi': r['ecart_opp_moins_gouv'] + r['ic'], 'n': r['n_opp'] + r['n_gouv']}
                 for r in R['ecart_camps_par_annee'] if r['chambre'] == s]} for s in ('assemblee', 'italia')]
    # chart 6: polarisation Italy
    pol = [r for r in R['polarisation'] if r['chambre'] == 'italia']
    D['pol'] = [{'name': 'écart entre le groupe le plus en colère et le plus calme', 'slot': 7, 'pts': [{'x': r['annee'], 'y': r['ecart_max_min'], 'lo': r['ic_bas'], 'hi': r['ic_haut'], 'n': r['n_groupes'], 'note': f"{sn(r['plus_en_colere'])} contre {sn(r['plus_calme'])}"} for r in pol]},
                {'name': 'écart attendu par le seul hasard', 'slot': 0, 'pts': [{'x': r['annee'], 'y': r['ecart_du_au_hasard'], 'lo': r['ecart_du_au_hasard'], 'hi': r['ecart_du_au_hasard'], 'n': r['n_groupes']} for r in pol]}]
    # chart 7: coverage per method per year (France)
    cy = [r for r in R['couverture_par_annee'] if r['chambre'] == 'assemblee']
    D['cov'] = [{'name': nm, 'slot': sl, 'pts': [{'x': r['annee'], 'y': r[k], 'lo': r[k], 'hi': r[k], 'n': r['n_lignes']} for r in cy]}
                for nm, k, sl in [('auto-déclaration', 'auto', 1), ('applaudissements', 'applaudissements', 2), ('annonce du président', 'annonce', 3)]]
    # tables
    def tr(cells): return '<tr>' + ''.join(f'<td>{c}</td>' for c in cells) + '</tr>'
    t_cov = ''.join(tr([CH[s], f"{v['n_lignes']:,}".replace(',', ' '),
                       *( [f"{v['m_self']} ({v['annees_par_methode']['m_self'][0]}-{v['annees_par_methode']['m_self'][1]})",
                           f"{v['m_appl']} ({v['annees_par_methode']['m_appl'][0]}-{v['annees_par_methode']['m_appl'][1]})",
                           f"{v['m_chair']} ({v['annees_par_methode']['m_chair'][0]}-{v['annees_par_methode']['m_chair'][1]})", '-']
                          if s != 'italia' else ['-', '-', '-', f"{v['it']:,} (2018-2022)".replace(',', ' ')]),
                       f"{v['label_principal'] / v['n_lignes'] * 100:.1f} %".replace('.', ',') + (' (60 % en 2018-2022)' if s == 'italia' else '')]) for s, v in cov.items())
    t_grp = ''
    for s in ('assemblee', 'senat', 'italia'):
        for g_, v in sorted(R['par_groupe'][s].items(), key=lambda k: -k[1]['colere_aj']):
            t_grp += tr([CH[s], sn(g_), v['n'], f"{f(v['colere_aj'])} ± {f(v['colere_aj_ic'])}", f(v['colere']), f(v['valence'], 3), f(v['arousal'], 3)])
    t_sw = ''
    for e in R['changements']:
        for r in e['groupes']:
            if r['groupe'] == 'MISTO': continue
            t_sw += tr([e['evenement'], sn(r['groupe']), f"{r['camp_avant'] or '-'} → {r['camp_apres'] or '-'}", f"{f(r['avant'])} (n {r['n_avant']})", f"{f(r['apres'])} (n {r['n_apres']})",
                        f"{'+' if r['ecart'] >= 0 else ''}{f(r['ecart'])} ± {f(r['ecart_ic'])}"])
    t_sw_eff = ''.join(tr([e['evenement'], f"{'+' if e['effet_opposition_did']['effet_opp'] >= 0 else ''}{f(e['effet_opposition_did']['effet_opp'])} ± {f(e['effet_opposition_did']['ic'])}", e['effet_opposition_did']['groupes_qui_changent']])
                       for e in R['changements'] if e['effet_opposition_did'])
    t_ag = ''.join(tr([k.replace('self', 'auto-déclaration').replace('appl', 'applaudissements').replace('chair', 'annonce'), v['n'], f"{v['accord_groupe'] * 100:.0f} %", f"{v['accord_bloc'] * 100:.0f} %"]) for k, v in ag.items() if 'n' in v)
    t_names = ''.join(tr([sn(k), v]) for k, v in GFULL.items())
    t_src = ''.join(f'<li>{k}: <a href="{v}">{v.split("//")[1][:60]}</a></li>' for k, v in R['sources_camps'].items())
    fr, it_, se = eo['assemblee'], eo['italia'], eo['senat']
    pf = lambda x: ('+' if x >= 0 else '') + f(x)
    soc = next(r for r in R['changements'][0]['groupes'] if r['groupe'] == 'SOC')
    fp = R['par_groupe_et_periode']['assemblee']; ip = R['par_groupe_et_periode']['italia']
    m5 = R['par_groupe']['italia']['M5S']['colere_aj']; fdi = R['par_groupe']['italia']['FDI']['colere_aj']
    html = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Colère par groupe</title><style>
:root{{--bg:#fff;--s1:#f6f6f4;--t1:#191919;--t2:#666;--line:#e3e3e0;--c0:#9a9a9a;--c1:#257de0;--c2:#f47230;--c3:#00b894;--c4:#f2a600;--c5:#ee7fac;--c6:#008a17;--c7:#6a4ce2;--c8:#ec4647}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#141414;--s1:#1d1d1d;--t1:#efefef;--t2:#9c9c9c;--line:#333;--c0:#777;--c1:#338ced;--c2:#e76624;--c3:#00a888;--c4:#d28e05;--c5:#e24d8b;--c6:#0aac23;--c7:#9887ef;--c8:#eb6263}}}}
:root[data-theme="dark"]{{--bg:#141414;--s1:#1d1d1d;--t1:#efefef;--t2:#9c9c9c;--line:#333;--c0:#777;--c1:#338ced;--c2:#e76624;--c3:#00a888;--c4:#d28e05;--c5:#e24d8b;--c6:#0aac23;--c7:#9887ef;--c8:#eb6263}}
body{{background:var(--bg);color:var(--t1);font:15px/1.5 system-ui,-apple-system,sans-serif;margin:0}}main{{max-width:960px;margin:0 auto;padding:24px 16px 64px}}
h1{{font-size:26px;margin:0 0 8px}}h2{{font-size:19px;margin:40px 0 8px}}p,li{{max-width:72ch}}.lead{{font-size:18px;background:var(--s1);padding:16px;border-radius:8px}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:16px 0}}.tile{{background:var(--s1);border-radius:8px;padding:12px}}.tile b{{font-size:24px;display:block}}.tile span{{color:var(--t2);font-size:13px}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}}td,th{{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}}th{{color:var(--t2);font-weight:500}}
.wrap{{overflow-x:auto}}.chart{{position:relative;margin:8px 0}}.chart svg{{width:100%;height:auto;display:block}}.legend{{display:flex;flex-wrap:wrap;gap:12px;font-size:13px;color:var(--t2)}}.legend i{{display:inline-block;width:10px;height:10px;border-radius:5px;margin-right:4px;vertical-align:middle}}
.tip{{position:absolute;pointer-events:none;background:var(--t1);color:var(--bg);font-size:12px;padding:4px 8px;border-radius:4px;opacity:0;white-space:nowrap}}.note{{color:var(--t2);font-size:13px}}a{{color:var(--c1)}}
</style></head><body><main>
<h1>La colère parlementaire, groupe par groupe</h1>
<p class="lead"><b>Réponse.</b> En France, un même groupe parle avec plus de mots de colère quand il est dans l'opposition ({pf(fr['effet_opp'])} point de pourcentage des mots, intervalle de confiance (IC) à 95 % ± {f(fr['ic'])}); en Italie, ce n'est pas le cas ({pf(it_['effet_opp'])} ± {f(it_['ic'])}), et le Movimento 5 Stelle (M5S) reste le groupe le plus en colère, au gouvernement comme ailleurs.</p>
<div class="tiles">
<div class="tile"><b>{pf(fr['effet_opp'])} pt</b><span>Assemblée nationale: effet du passage dans l'opposition, même groupe, IC ± {f(fr['ic'])}. Sans les lignes à réactions hostiles: {pf(rb['assemblee']['effet_opp'])} ± {f(rb['assemblee']['ic'])}.</span></div>
<div class="tile"><b>{pf(it_['effet_opp'])} pt</b><span>Camera dei deputati, même mesure, IC ± {f(it_['ic'])}: pas d'effet.</span></div>
<div class="tile"><b>{pf(se['effet_opp'])} pt</b><span>Sénat, même mesure, IC ± {f(se['ic'])}: même sens que l'Assemblée, trop peu de lignes.</span></div>
<div class="tile"><b>{f(m5)} %</b><span>M5S, colère moyenne (contre {f(fdi)} % pour Fratelli d'Italia (FdI)), en % des mots.</span></div>
</div>
<p class="note">Mesure: la colère est la part des mots à valence négative et à arousal élevé (variable ctx_negative_high_arousal_fraction du jeu de données, lexique émotionnel NRC fourni par les organisateurs). Elle est ajustée pour la longueur et le thème. Niveau moyen: environ 2,3 % des mots. Lignes analysées: les lignes substantielles définies dans trends.py. Aucun nom de personne n'est extrait ni publié: seul le groupe est gardé.</p>

<h2>1. Gouvernement contre opposition</h2>
<p>Dans les deux chambres françaises, l'opposition est plus en colère. À la Camera, c'est l'inverse, car le M5S, très en colère, gouverne pendant toute la période.</p>
<div class="chart" id="c_camps"></div>

<h2>2. Un groupe qui change de camp change-t-il de ton ?</h2>
<p>France, juin 2012. Les socialistes passent au gouvernement: leur colère baisse de {f(-soc['ecart'])} point (IC ± {f(soc['ecart_ic'])}). Sur des législatures entières, l'Union pour un mouvement populaire (UMP) passe de {f(fp['2007-2012|LR']['colere_aj'])} à {f(fp['2012-2017|LR']['colere_aj'])} % dans l'opposition. Les socialistes passent de {f(fp['2007-2012|SOC']['colere_aj'])} à {f(fp['2012-2017|SOC']['colere_aj'])} %. C'est le schéma d'Algan et coauteurs aux États-Unis: l'écart partisan suit le contrôle du pouvoir.</p>
<p>Italie. En septembre 2019, la Lega passe dans l'opposition et sa colère baisse un peu. En février 2021, avec Draghi, tous les groupes se calment, y compris Fratelli d'Italia, seul grand groupe d'opposition. Le ton suit la période plus que le camp.</p>
<div class="legend"><span><i style="background:var(--c1)"></i>au gouvernement</span><span><i style="background:var(--c2)"></i>dans l'opposition</span><span><i style="background:var(--c0)"></i>camp non attribué</span></div>
<div class="chart" id="c_fr"></div><div class="chart" id="c_it"></div>
<p class="note">Effet du passage dans l'opposition, même groupe, fenêtre autour de chaque événement (double différence: les groupes qui changent de camp contre ceux qui restent):</p>
<div class="wrap"><table><tr><th>Événement</th><th>Effet (point de %)</th><th>Groupes qui changent</th></tr>{t_sw_eff}</table></div>
<details><summary>Détail par groupe et par événement</summary><div class="wrap"><table><tr><th>Événement</th><th>Groupe</th><th>Camp</th><th>Avant</th><th>Après</th><th>Écart</th></tr>{t_sw}</table></div></details>
<p class="note">Juin 2022 en France: pas de changement de camp, et trop peu de lignes étiquetées après 2014 pour conclure. Octobre 2022 en Italie (Meloni): hors des données, qui s'arrêtent le 28 septembre 2022. Avril 2018 (Conte I): le préfixe de groupe n'existe qu'à partir d'avril 2018, donc pas de période « avant ».</p>

<h2>3. Italie, année par année</h2>
<p>Le M5S est le plus en colère chaque année de 2018 à 2021. La colère baisse partout en 2021 et 2022.</p>
<div class="chart" id="c_ity"></div>

<h2>4. Polarisation</h2>
<p>Écart entre le groupe le plus en colère et le plus calme, à la Camera. Il dépasse nettement l'écart que produirait le seul hasard. Pas de tendance nette sur cinq ans. En France, trop peu de groupes ont assez de lignes par année: l'écart par législature est dans la partie 2.</p>
<div class="chart" id="c_pol"></div>
<p>Écart opposition moins gouvernement, par année. En France, il est positif jusqu'en 2012 puis se resserre. En Italie, il est négatif jusqu'en 2021.</p>
<div class="chart" id="c_gap"></div>

<h2>5. Tous les groupes</h2>
<div class="wrap"><table><tr><th>Chambre</th><th>Groupe</th><th>Lignes</th><th>Colère ajustée, % ± IC</th><th>Colère brute</th><th>Valence</th><th>Arousal</th></tr>{t_grp}</table></div>
<p class="note">Valence: 0 très négatif, 1 très positif. Arousal: 0 calme, 1 excité. En France, les groupes les plus en colère ont aussi la valence la plus basse (communistes 0,55). En Italie, non: le M5S a une valence moyenne. L'arousal varie peu entre groupes.</p>

<h2>6. D'où viennent les étiquettes</h2>
<p>Seulement des transcriptions. Italie: le groupe entre parenthèses en tête de ligne, par exemple « (FDI). ». France: trois signaux dans le texte.</p>
<ul><li><b>Auto-déclaration</b>: « au nom du groupe X », « pour le groupe X », « le groupe X votera ». Vérification manuelle: 20 sur 20 justes.</li>
<li><b>Applaudissements</b>: « (Applaudissements sur les bancs du groupe X.) » dans le discours; on garde le groupe dominant. Accord avec l'auto-déclaration: {ag['self vs appl']['accord_groupe'] * 100:.0f} % pour le groupe, {ag['self vs appl']['accord_bloc'] * 100:.0f} % pour le bloc (les erreurs: un orateur centriste applaudi surtout par l'UMP).</li>
<li><b>Annonce du président</b>: « La parole est à M./Mme X, pour le groupe Y. », puis la ligne substantielle suivante du même jour. Vérification manuelle: 15 sur 20 justes. Accord avec les applaudissements: {ag['chair vs appl']['accord_groupe'] * 100:.0f} %. Cause: le jeu d'entraînement ne garde qu'environ 70 % des lignes; la ligne annoncée manque souvent, et la suivante est alors un ministre ou un autre orateur. Cette méthode est trop bruitée: elle est exclue du résultat principal.</li></ul>
<div class="wrap"><table><tr><th>Chambre</th><th>Lignes substantielles</th><th>Auto-déclaration</th><th>Applaudissements</th><th>Annonce</th><th>Préfixe (Italie)</th><th>Part étiquetée</th></tr>{t_cov}</table></div>
<div class="wrap"><table><tr><th>Paire de méthodes</th><th>Lignes en commun</th><th>Même groupe</th><th>Même bloc</th></tr>{t_ag}</table></div>
<p>Nombre de lignes étiquetées par méthode, Assemblée nationale:</p>
<div class="chart" id="c_cov"></div>

<h2>7. Biais connus</h2>
<ul><li>Applaudissements: transcrits à l'Assemblée jusqu'en 2013 seulement; presque absents au Sénat. Avant 2014, la France est donc mesurée surtout sur des discours applaudis; après 2014, sur des explications de vote.</li>
<li>France: moins de 3 % des lignes sont étiquetées. Les effectifs par groupe et par année sont faibles; le fichier CSV les marque « faible effectif » sous 100 lignes.</li>
<li>Les directives de séance (« Protestations sur les bancs... ») contiennent des mots du lexique que l'orateur n'a pas dits. Sans ces lignes, l'effet français reste ({pf(rb['assemblee']['effet_opp'])} ± {f(rb['assemblee']['ic'])}).</li>
<li>Italie: le préfixe couvre environ 60 % des lignes substantielles de 2018 à 2022. On ne sait pas si les lignes sans préfixe ont le même profil.</li>
<li>Ministres: en France, un discours de ministre peut être applaudi par la majorité. Les lignes qui commencent par « Monsieur le député » ou « Madame la sénatrice » sont exclues de la méthode des applaudissements, mais pas toutes les réponses de ministres sont détectées.</li>
<li>Royaume-Uni et États-Unis: aucun parti dans les données. Non traités.</li></ul>

<h2>8. Noms des groupes et camps</h2>
<div class="wrap"><table><tr><th>Code</th><th>Nom complet et variantes fusionnées</th></tr>{t_names}</table></div>
<p>Camp au gouvernement ou dans l'opposition: faits publics, par législature ou par gouvernement. Les groupes « minoritaires » qui soutiennent le gouvernement (MoDem, Agir ensemble, Horizons) sont comptés au gouvernement. Les écologistes comptent au gouvernement jusqu'en avril 2014. Les cas ambigus (Union centriste et RDSE au Sénat après 2017, Misto) restent sans camp. Sources:</p><ul>{t_src}</ul>
<p class="note">Fichiers: partis.py (code), results.json (tous les chiffres), aggregats_groupe_annee_chambre.csv (groupe et camp par année et par chambre, pour le site).</p>
</main>
<script>
const D={json.dumps(D, ensure_ascii=False)};
const css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmt=x=>x.toFixed(2).replace('.',',');
function tipOf(el){{let t=el.querySelector('.tip');if(!t){{t=document.createElement('div');t.className='tip';el.appendChild(t);}}return t;}}
function show(el,ev,html){{const t=tipOf(el),r=el.getBoundingClientRect();t.innerHTML=html;t.style.opacity=1;let x=ev.clientX-r.left+12;if(x>r.width-200)x-=220;t.style.left=x+'px';t.style.top=(ev.clientY-r.top-30)+'px';}}
function hide(el){{tipOf(el).style.opacity=0;}}
function dots(id,rows,xl){{
  const el=document.getElementById(id),W=900,lh=22,L=260,R=30,T=10,H=T+rows.length*lh+44;
  const lo=Math.min(...rows.map(r=>r.lo)),hi=Math.max(...rows.map(r=>r.hi)),a=Math.floor(lo*2)/2,b=Math.ceil(hi*2)/2,X=v=>L+(v-a)/(b-a)*(W-L-R);
  let s=`<svg viewBox="0 0 ${{W}} ${{H}}" role="img">`;
  for(let v=a;v<=b+1e-9;v+=0.5)s+=`<line x1="${{X(v)}}" x2="${{X(v)}}" y1="${{T}}" y2="${{H-40}}" stroke="var(--line)"/><text x="${{X(v)}}" y="${{H-24}}" font-size="12" fill="var(--t2)" text-anchor="middle">${{fmt(v)}}</text>`;
  rows.forEach((r,i)=>{{const y=T+i*lh+lh/2,c=`var(--c${{r.c}})`;
    s+=`<text x="${{L-8}}" y="${{y+4}}" font-size="12" fill="var(--t1)" text-anchor="end">${{r.label}}</text><line x1="${{X(r.lo)}}" x2="${{X(r.hi)}}" y1="${{y}}" y2="${{y}}" stroke="${{c}}" stroke-width="2" stroke-linecap="round"/><circle cx="${{X(r.y)}}" cy="${{y}}" r="5" fill="${{c}}" stroke="var(--bg)" stroke-width="2"/>
    <rect class="hit" data-i="${{i}}" x="${{L}}" y="${{y-lh/2}}" width="${{W-L-R}}" height="${{lh}}" fill="transparent"/>`;}});
  s+=`<text x="${{W-R}}" y="${{H-2}}" font-size="12" fill="var(--t2)" text-anchor="end">${{xl}}</text></svg>`;el.innerHTML=s;
  el.querySelectorAll('.hit').forEach(h=>{{const r=rows[+h.dataset.i];h.onmousemove=e=>show(el,e,`${{r.label}}: <b>${{fmt(r.y)}} %</b> [${{fmt(r.lo)}} ; ${{fmt(r.hi)}}], ${{r.n}} lignes`);h.onmouseleave=()=>hide(el);}});
}}
function lines(id,series,yl,zero){{
  const el=document.getElementById(id),W=900,H=300,L=50,R=20,T=14,B=36;const all=series.flatMap(s=>s.pts);
  const xs=[...new Set(all.map(p=>p.x))].sort((a,b)=>a-b),x0=xs[0],x1=xs[xs.length-1];
  let ylo=Math.min(...all.map(p=>p.lo)),yhi=Math.max(...all.map(p=>p.hi));if(zero){{ylo=Math.min(ylo,0);}}
  const st=(yhi-ylo)>20?Math.pow(10,Math.floor(Math.log10(yhi-ylo))):0.5;ylo=Math.floor(ylo/st)*st;yhi=Math.ceil(yhi/st)*st;
  const X=v=>L+(x1===x0?0.5:(v-x0)/(x1-x0))*(W-L-R),Y=v=>T+(1-(v-ylo)/(yhi-ylo))*(H-T-B);
  let s=`<svg viewBox="0 0 ${{W}} ${{H}}" role="img">`;
  for(let v=ylo;v<=yhi+1e-9;v+=st)s+=`<line x1="${{L}}" x2="${{W-R}}" y1="${{Y(v)}}" y2="${{Y(v)}}" stroke="var(--line)"/><text x="${{L-6}}" y="${{Y(v)+4}}" font-size="12" fill="var(--t2)" text-anchor="end">${{st<1?fmt(v):v}}</text>`;
  xs.forEach(v=>s+=`<text x="${{X(v)}}" y="${{H-14}}" font-size="12" fill="var(--t2)" text-anchor="middle">${{v}}</text>`);
  if(zero)s+=`<line x1="${{L}}" x2="${{W-R}}" y1="${{Y(0)}}" y2="${{Y(0)}}" stroke="var(--t2)"/>`;
  series.forEach(se=>{{const c=`var(--c${{se.slot}})`,p=se.pts;if(!p.length)return;
    if(p.some(q=>q.hi>q.lo))s+=`<path d="M${{p.map(q=>X(q.x)+','+Y(q.hi)).join('L')}}L${{p.slice().reverse().map(q=>X(q.x)+','+Y(q.lo)).join('L')}}Z" fill="${{c}}" opacity="0.12"/>`;
    s+=`<path d="${{p.map((q,i)=>(i&&q.x-p[i-1].x<=1?'L':'M')+X(q.x)+','+Y(q.y)).join('')}}" fill="none" stroke="${{c}}" stroke-width="2" ${{se.slot===0?'stroke-dasharray="4 4"':''}}/>`;
    p.forEach(q=>s+=`<circle cx="${{X(q.x)}}" cy="${{Y(q.y)}}" r="4" fill="${{q.camp==='opposition'?'var(--bg)':c}}" stroke="${{c}}" stroke-width="2"/>`);}});
  s+=`<text x="${{L}}" y="10" font-size="12" fill="var(--t2)">${{yl}}</text><line class="cross" x1="0" x2="0" y1="${{T}}" y2="${{H-B}}" stroke="var(--t2)" opacity="0"/><rect class="hit" x="${{L}}" y="${{T}}" width="${{W-L-R}}" height="${{H-T-B}}" fill="transparent"/></svg>`;
  el.innerHTML=`<div class="legend">${{series.map(se=>`<span><i style="background:var(--c${{se.slot}})"></i>${{se.name}}</span>`).join('')}}</div>`+s;
  const sv=el.querySelector('svg'),hit=el.querySelector('.hit'),cr=el.querySelector('.cross');
  hit.onmousemove=e=>{{const r=sv.getBoundingClientRect(),vx=(e.clientX-r.left)*W/r.width;const xv=xs.reduce((a,b)=>Math.abs(X(b)-vx)<Math.abs(X(a)-vx)?b:a);cr.setAttribute('x1',X(xv));cr.setAttribute('x2',X(xv));cr.setAttribute('opacity',.5);
    show(el,e,`<b>${{xv}}</b><br>`+series.map(se=>{{const q=se.pts.find(p=>p.x===xv);return q?`${{se.name}}: ${{st<1?fmt(q.y):q.y}}${{q.hi>q.lo?` [${{fmt(q.lo)}} ; ${{fmt(q.hi)}}]`:''}}${{q.camp?' ('+q.camp+')':''}}${{q.note?' '+q.note:''}}`:''}}).filter(Boolean).join('<br>'));}};
  hit.onmouseleave=()=>{{hide(el);cr.setAttribute('opacity',0);}};
}}
function draw(){{
dots('c_camps',D.camps,'colère ajustée, % des mots (IC 95 %)');
dots('c_fr',D.fr_per,'Assemblée nationale, par législature et par groupe');
dots('c_it',D.it_per,'Camera dei deputati, par gouvernement et par groupe');
lines('c_ity',D.it_year,'colère ajustée, % des mots (rond vide: groupe dans l\\'opposition)');
lines('c_pol',D.pol,'écart en points de % des mots, Camera dei deputati');
lines('c_gap',D.gap,'opposition moins gouvernement, points de % des mots',true);
lines('c_cov',D.cov,'lignes étiquetées par année');
}}
draw();
</script></body></html>"""
    assert '—' not in html, 'em dash'
    open(P / 'partis.html', 'w').write(html)
    print('report', P / 'partis.html', len(html))


if __name__ == '__main__':
    args = sys.argv[1:] or ['labels', 'analyse', 'report']
    if 'labels' in args: labels()
    if 'check' in args: check()
    if 'analyse' in args: analyse()
    if 'report' in args or not sys.argv[1:]: report()
