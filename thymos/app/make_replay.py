"""Rejouer: one dot = one speech of a month, colour = valence, size = arousal, z-scored within each chamber.
Assemblée, Sénat, Commons, Congress: k4_v3_fixed (shipped) on test.parquet. Camera: no k4 exists for Italy; uses the contest lexicon (nrc_V_mean, nrc_A_mean) on italy.parquet,
group known 2018-2022 from eda-v2/partis/rows_labelled.parquet. Substantive rows only (rule of eda-v2/trends.py). Writes replay.js.
Run: /Users/magloireguillet/Code/Democracy-AI/.venv/bin/python -I make_replay.py"""
import json, base64, pathlib
import duckdb, numpy as np, pandas as pd
H = pathlib.Path('/Users/magloireguillet/Downloads/hackathon'); CA = H / 'eda-v2/cache'; OUT = pathlib.Path(__file__).resolve().parent / 'replay.js'
con = duckdb.connect(); con.execute("SET threads=8")
SUBST = "n_words > 5 AND NOT is_video AND category NOT IN ('chair_procedural','formula_opinion','placeholder') AND nrc_hit_count_log > 0 AND date IS NOT NULL"
k4 = f"read_csv_auto('{H / 'nuit/components/k4_v3_fixed.csv'}')"
a = con.execute(f"""SELECT p.source s, substr(p.date,1,7) m, k.valence_chunks_weighted_mean v, k.arousal_chunks_weighted_mean a, NULL::VARCHAR g
  FROM '{CA / 'test.parquet'}' p JOIN '{CA / 'test_tags.parquet'}' t USING (id) JOIN {k4} k ON k.id = CAST(p.id AS BIGINT) WHERE {SUBST.replace('n_words','p.n_words').replace('is_video','p.is_video').replace('nrc_hit','p.nrc_hit').replace('date IS','p.date IS')}""").df()
b = con.execute(f"""SELECT 'italia' s, substr(p.date,1,7) m, p.nrc_V_mean v, p.nrc_A_mean a, r.grp g
  FROM '{CA / 'italy.parquet'}' p JOIN '{CA / 'italy_tags.parquet'}' t USING (id) LEFT JOIN '{H / 'eda-v2/partis/rows_labelled.parquet'}' r USING (id)
  WHERE {SUBST.replace('n_words','p.n_words').replace('is_video','p.is_video').replace('nrc_hit','p.nrc_hit').replace('date IS','p.date IS')}""").df()
d = pd.concat([a, b]); d = d[d.m.str.match(r'^\d{4}-\d{2}$')]
# Camera 2018-2022: keep rows whose group is known, so arcs are meaningful
d = d[~((d.s == 'italia') & d.m.between('2018-01', '2022-12') & d.g.isna())]
ORDER = ['LEU', 'PD', 'IV', 'M5S', 'MISTO', 'IPF', 'CI', 'FI', 'LEGA', 'FDI']
gi = {g: i + 1 for i, g in enumerate(ORDER)}
out = {'months0': '1988-01', 'groups': ORDER, 'src': {}, 'ch': {}}
rng = np.random.default_rng(7)
for s, x in d.groupby('s'):
    mv, sv, ma, sa = x.v.mean(), x.v.std(), x.a.mean(), x.a.std()
    out['src'][s] = {'v_mean': round(mv, 4), 'v_sd': round(sv, 4), 'a_mean': round(ma, 4), 'a_sd': round(sa, 4), 'n': len(x)}
    cm = {}
    for m, y in x.groupby('m'):
        if len(y) < 10: continue
        idx = (int(m[:4]) - 1988) * 12 + int(m[5:]) - 1
        z = y.sample(min(150, len(y)), random_state=int(rng.integers(1e9)))
        zv = np.clip((z.v - mv) / sv, -2.5, 2.5); za = np.clip((z.a - ma) / sa, -2.5, 2.5)
        g = z.g.map(gi).fillna(0).astype(int).values
        o = np.argsort(g, kind="stable")  # by group only (random order inside): seat position never encodes the score
        by = np.stack([np.round((zv.values[o] + 2.5) * 50), np.round((za.values[o] + 2.5) * 50), g[o]], 1).astype(np.uint8).ravel()
        cm[idx] = [round(y.v.mean(), 3), round(y.a.mean(), 3), len(y), base64.b64encode(by.tobytes()).decode()]
    out['ch'][s] = cm
    print(s, len(cm), 'months', len(x), 'rows')
OUT.write_text('window.REPLAY = ' + json.dumps(out, separators=(',', ':')) + ';\n'); print(OUT, OUT.stat().st_size)
