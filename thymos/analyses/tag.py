"""Stage 1: per row, procedural category (team's validated detector) and primary theme (organisers' dictionary,
language column chosen per chamber: FR for assemblee/senat, EN for uk_commons/us_congress, IT for italia).
Theme rule copied from the team's lib/themes.py: firm terms 1, polysemous 0.5, primary = top score >= 1, else 'none'."""
import sys, duckdb, pathlib, openpyxl
REPO = pathlib.Path('/Users/magloireguillet/Code/Democracy-AI/skills/parliament-preprocessing/scripts/procedural')
sys.path.insert(0, str(REPO))
from rules import classify  # noqa: E402
D = pathlib.Path('/Users/magloireguillet/Downloads/hackathon'); C = D / 'eda-v2' / 'cache'
THEMES = ["economy", "finance", "social", "immigration", "europe", "climate", "health", "institutions", "defense", "digital"]
PROCEDURE = {"assemblée nationale", "sénat", "senate", "parliament", "national assembly", "parlamento", "senato",
             "parlement", "camera dei deputati", "ordine del giorno", "ordre du jour", "agenda", "emendamenti"}
LANG = {'assemblee': 1, 'senat': 1, 'uk_commons': 2, 'us_congress': 2, 'italia': 3}

def terms(col):
    wb = openpyxl.load_workbook(D / 'dictionnaire_thematiques_parlement.xlsx', read_only=True)
    out = {}
    for th, ws in zip(THEMES, wb.worksheets):
        strict, acro, poly = set(), set(), set()
        for r in ws.iter_rows(values_only=True):
            if not isinstance(r[0], int) or not r[col]: continue
            t = str(r[col]).strip()
            if t.lower() in PROCEDURE: continue
            if len(t) <= 5 and t.upper() == t and any(ch.isalpha() for ch in t): acro.add(t)
            elif r[5]: poly.add(t.lower())
            else: strict.add(t.lower())
        out[th] = (strict, acro - poly, poly - strict)
    return out

def literal(w):
    one = {"'": "['’]", **{c: "\\" + c for c in ".+*?()[]{}|^$\\-"}}
    return "".join(c if c.isalnum() else 2 * one.get(c, c) for c in w)

def pat(ws):
    alt = "|".join(literal(w) for w in sorted(ws, key=len, reverse=True))
    return rf"(?:^|[^\pL\pN])(?:{alt})(?:[^\pL\pN]|$)".replace("'", "''")

def theme_sql(col):
    parts = []
    for th, (s, a, p) in terms(col).items():
        firm = f"len(regexp_extract_all(ld, '{pat(s)}'))" if s else "0"
        if a: firm += f" + len(regexp_extract_all(d, '{pat(a)}'))"
        poly = f"0.5*len(regexp_extract_all(ld, '{pat(p)}'))" if p else "0"
        parts.append(f"({firm} + {poly}) AS s_{th}")
    return ", ".join(parts)

def run(name):
    con = duckdb.connect(); con.execute("SET threads=8; SET memory_limit='10GB'")
    src = f"'{C}/{name}.parquet'"
    df = con.execute(f"SELECT id, source, clean_text FROM {src}").df()
    df['category'] = [classify(t or '', s).category.value for t, s in zip(df.clean_text, df.source)]
    con.register('cat', df[['id', 'category']])
    pieces = []
    for s in df.source.unique():
        dbl = r"regexp_replace({}, '([^\pL\pN])', '\1\1', 'g')"
        pieces.append(f"""SELECT id, {theme_sql(LANG[s])} FROM (SELECT id, {dbl.format('clean_text')} AS d,
            {dbl.format('lower(clean_text)')} AS ld FROM {src} WHERE source = '{s}')""")
    sc = " + 0*0, ".join([])  # noqa
    top = "greatest(" + ", ".join(f"s_{t}" for t in THEMES) + ")"
    first = "CASE " + " ".join(f"WHEN s_{t} = {top} THEN '{t}'" for t in THEMES) + " END"
    con.execute(f"""COPY (SELECT t.id, c.category, CASE WHEN {top} >= 1 THEN {first} ELSE 'none' END AS theme
        FROM ({' UNION ALL '.join(pieces)}) t JOIN cat c USING (id)) TO '{C}/{name}_tags.parquet' (FORMAT parquet)""")
    print(name, con.execute(f"SELECT category, count(*) FROM '{C}/{name}_tags.parquet' GROUP BY 1 ORDER BY 2 DESC").fetchall())
    print(name, con.execute(f"SELECT theme, count(*) FROM '{C}/{name}_tags.parquet' GROUP BY 1 ORDER BY 2 DESC").fetchall())

for a in sys.argv[1:]: run(a)
