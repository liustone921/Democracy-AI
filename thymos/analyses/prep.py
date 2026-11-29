"""Stage 0: CSV -> Parquet cache with derived columns (word count, normalized text, flags)."""
import sys, duckdb, pathlib
D = pathlib.Path('/Users/magloireguillet/Downloads/hackathon')
C = D / 'eda-v2' / 'cache'
con = duckdb.connect(); con.execute("SET threads=8; SET memory_limit='10GB'")
VIDEO = r"^(intervention uniquement disponible en vid[eé]o\.?( consulter la vid[eé]o en cliquant (sur la miniature|ici))?\.?|\(disponible uniquement en vid[eé]o\))$"
def build(name, src, italy=False, extra=''):
    numeric = con.execute(f"DESCRIBE SELECT * FROM read_csv('{src}', sample_size=20000)").df()
    cols = [c for c in numeric.column_name if c not in ('id','clean_text','date','source')]
    sel = ", ".join(f'TRY_CAST("{c}" AS DOUBLE) AS "{c}"' for c in cols)
    idc = "'it-' || CAST(row_number() OVER () AS VARCHAR) AS id, 'italia' AS source" if italy else "id, source"
    con.execute(f"""COPY (
      WITH r AS (SELECT * FROM read_csv('{src}', all_varchar=true, header=true, ignore_errors=true {extra}))
      SELECT {idc}, clean_text, date, TRY_CAST(substr(date,1,4) AS INT) AS year, {sel},
        regexp_replace(lower(trim(coalesce(clean_text,''))), '\\s+', ' ', 'g') AS norm_text,
        len(regexp_split_to_array(trim(coalesce(clean_text,'')), '\\s+')) - (trim(coalesce(clean_text,''))='')::INT AS n_words
      FROM r) TO '{C}/{name}.parquet' (FORMAT parquet)""")
    con.execute(f"COPY (SELECT *, regexp_full_match(norm_text, '{VIDEO}') AS is_video FROM '{C}/{name}.parquet') TO '{C}/{name}_x.parquet' (FORMAT parquet)")
    (C/f'{name}.parquet').unlink(); (C/f'{name}_x.parquet').rename(C/f'{name}.parquet')
    print(name, con.execute(f"SELECT count(*), sum(is_video::INT), min(year), max(year) FROM '{C}/{name}.parquet'").fetchall())
for a in sys.argv[1:]:
    if a == 'test': build('test', D/'x_test_final.csv')
    if a == 'italy': build('italy', D/'x_Italia.csv', italy=True)
    if a == 'train': build('train', D/'x_train_final.csv')
# Plan B while x_train_final.csv is still downloading: complete prefix of the partial download + sample_x_test.csv
# (10 000 train ids, all four chambers). Run: python -I prep.py trainb
if 'trainb' in sys.argv[1:]:
    build('partial', C / 'partial.csv'); build('sample', D / 'sample_x_test.csv')
    con.execute(f"""COPY (SELECT * FROM '{C}/partial.parquet' UNION ALL BY NAME
        SELECT * FROM '{C}/sample.parquet' WHERE id NOT IN (SELECT id FROM '{C}/partial.parquet'))
        TO '{C}/trainb.parquet' (FORMAT parquet)""")
    print(con.execute(f"SELECT source, count(*) FROM '{C}/trainb.parquet' GROUP BY 1 ORDER BY 1").fetchall())
