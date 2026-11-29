"""Groupes: hemicycle by political group (never a person). Group-year anger from eda-v2/partis/aggregats_groupe_annee_chambre.csv,
3 real sentences per group (no names) from rows_labelled.parquet joined to the text. Seat counts: see CAPABILITIES.md, SOURCES. Writes groups.js.
Run: /Users/magloireguillet/Code/Democracy-AI/.venv/bin/python -I make_groups.py"""
import json, re, pathlib
import duckdb, pandas as pd
H = pathlib.Path('/Users/magloireguillet/Downloads/hackathon'); P = H / 'eda-v2/partis'; CA = H / 'eda-v2/cache'
OUT = pathlib.Path(__file__).resolve().parent / 'groups.js'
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

agg = pd.read_csv(P / 'aggregats_groupe_annee_chambre.csv')
agg = agg[agg.niveau == 'groupe']
CHM = {'Assemblée nationale': 'assemblee', 'Camera dei deputati': 'italia', 'Sénat': 'senat'}
data = {}
for _, r in agg.iterrows():
    c = CHM.get(r.chambre)
    if not c: continue
    data.setdefault(c, {}).setdefault(str(int(r.annee)), {})[r.groupe] = {'n': int(r.n), 'colere': round(r.colere, 3), 'ic': round(r.colere_ic, 3), 'camp': r.camp if isinstance(r.camp, str) else None,
        'valence': round(r.valence, 4), 'arousal': round(r.arousal, 4), 'fiable': r.fiable}
con = duckdb.connect()
rows = con.execute(f"""WITH t AS (SELECT id, clean_text, n_words, is_video FROM '{CA / 'italy.parquet'}' UNION ALL SELECT id, clean_text, n_words, is_video FROM '{CA / 'train.parquet'}'),
  r AS (SELECT r.source, r.grp, r.year, r.date, r.g, t.clean_text FROM '{P / 'rows_labelled.parquet'}' r JOIN t USING (id) WHERE r.grp IS NOT NULL AND t.n_words BETWEEN 18 AND 90 AND NOT t.is_video),
  q AS (SELECT *, quantile_cont(g, .85) OVER (PARTITION BY source, grp) p85 FROM r)
  SELECT source, grp, year, date, g, clean_text FROM q WHERE g >= p85 ORDER BY hash(clean_text)""").fetchall()
sent = {}
for s, g, y, d, a, tx in rows:
    k = f'{s}|{g}'; t = clean(tx)
    if t and len(sent.setdefault(k, [])) < 3: sent[k].append({'t': t, 'g': round(a * 100, 2), 'd': str(d)[:10], 'grp': g})
# seat counts per group and legislature year (public facts about groups; sources in CAPABILITIES.md)
SEATS = {
 'italia': {'2018': {'M5S': 227, 'LEGA': 125, 'PD': 112, 'FI': 104, 'FDI': 32, 'LEU': 14, 'MISTO': 16},
            '2019': {'M5S': 216, 'LEGA': 125, 'PD': 88, 'FI': 97, 'FDI': 35, 'LEU': 12, 'MISTO': 27, 'IV': 29},
            '2020': {'M5S': 191, 'LEGA': 130, 'PD': 92, 'FI': 91, 'FDI': 33, 'LEU': 12, 'MISTO': 50, 'IV': 30},
            '2021': {'M5S': 158, 'LEGA': 133, 'PD': 94, 'FI': 79, 'FDI': 37, 'LEU': 12, 'MISTO': 66, 'IV': 29, 'CI': 21},
            '2022': {'M5S': 96, 'LEGA': 131, 'PD': 97, 'FI': 68, 'FDI': 40, 'LEU': 10, 'MISTO': 107, 'IV': 32, 'IPF': 49}},
 'assemblee': {**{str(y): {'COM': 20, 'SOC': 195, 'UDI': 24, 'LR': 304, 'NI': 13} for y in range(2007, 2012)},
               **{str(y): {'COM': 15, 'ECO': 18, 'SOC': 295, 'RRDP': 15, 'UDI': 29, 'LR': 196, 'NI': 9} for y in (2012, 2013)}}}
ORDER = {'italia': ['LEU', 'PD', 'IV', 'M5S', 'MISTO', 'IPF', 'CI', 'FI', 'LEGA', 'FDI'], 'assemblee': ['COM', 'ECO', 'SOC', 'RRDP', 'NI', 'UDI', 'LR']}
out = {'data': data, 'sent': sent, 'seats': SEATS, 'order': ORDER, 'src': 'eda-v2/partis/aggregats_groupe_annee_chambre.csv; phrases: eda-v2/partis/rows_labelled.parquet + eda-v2/cache/italy.parquet, train.parquet'}
OUT.write_text('window.GROUPS = ' + json.dumps(out, ensure_ascii=False, separators=(',', ':')) + ';\n')
print(OUT.stat().st_size, {k: sorted(v) for k, v in data.items()}, {k: len(v) for k, v in sent.items()})
