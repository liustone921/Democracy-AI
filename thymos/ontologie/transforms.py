"""Transforms of track A: build every object type and link type of ontologie.json
from the pipeline outputs only (entrees/ and the prospective results.json).

Run: /Users/magloireguillet/Code/Democracy-AI/.venv/bin/python -I transforms.py
Writes one CSV per object type and per link type in ./donnees/, and ./donnees/comptes.json.

Palantir pattern followed (see JOURNAL.md for the page behind each choice):
- one backing dataset per object type, built by a pipeline (Golden Hammer page: aggregation and
  scoring belong in pipelines, not in actions);
- the ML model reads object properties of Discours and its outputs are written back as properties,
  with the model version (Models in the Ontology, ModelInput model_version pinning);
- evaluations are tied to one model version and grouped in evaluation sets (Evaluations page).
"""
import hashlib, json, re, sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ICI = Path(__file__).resolve().parent
ENT = ICI.parent / "entrees"
PROSP = Path.home() / "Downloads/hackathon/eda-v2/prospective/results.json"
OUT = ICI / "donnees"
OUT.mkdir(exist_ok=True)
con = duckdb.connect()
COUNTS = {}


def save(name, df):
    df.to_csv(OUT / f"{name}.csv", index=False)
    COUNTS[name] = int(len(df))
    con.register(name, df)


# ------------------------------------------------------------------ source datasets
con.sql(f"create table raw as select * from read_csv_auto('{ENT/'discours_echantillon_5000.csv'}', sample_size=-1)")
agg = con.sql(f"select * from read_csv_auto('{ENT/'aggregats_groupe_annee_chambre.csv'}')").df()
trends = json.load(open(ENT / "trends.json"))
eda = json.load(open(ENT / "results.json"))
pro = json.load(open(PROSP)) if PROSP.exists() else None
feat = pd.read_excel(ENT / "Features_dictionary_EN_FR.xlsx", sheet_name="Français")

# ------------------------------------------------------------------ Chambre (core, 5 objects)
CH = {
    "assemblee": ("Assemblée nationale", "France", "fr", "Assemblée nationale"),
    "senat": ("Sénat", "France", "fr", None),
    "uk_commons": ("Chambre des communes", "Royaume-Uni", "en", None),
    "us_congress": ("Congrès des États-Unis", "États-Unis", "en", None),
    "italia": ("Chambre des députés", "Italie", "it", "Camera dei deputati"),
}
rows = []
for k, (nom, pays, lang, agg_name) in CH.items():
    p = (pro or {}).get("persistence", {}).get(k, {}).get("mois", {})
    span = (pro or {}).get("span", {}).get(k, [None, None])
    rows.append(dict(chambre_id=k, nom=nom, pays=pays, langue_texte=lang,
                     debut_corpus=span[0], fin_corpus=span[1],
                     n_discours_corpus=(pro or {}).get("n_rows", {}).get(k),
                     demi_vie_choc_mois=p.get("half_life"),
                     demi_vie_choc_ic_bas=(p.get("half_life_ci") or [None, None])[0],
                     demi_vie_choc_ic_haut=(p.get("half_life_ci") or [None, None])[1],
                     annees_rupture_format=",".join(map(str, trends["break_years"].get(k, [])))))
chambre = pd.DataFrame(rows)
save("Chambre", chambre)
AGGNAME = {v[3]: k for k, v in CH.items() if v[3]}

# ------------------------------------------------------------------ Theme + TermeThematique (core, from the dictionary)
THEME_IDS = ["economy", "finance", "social", "immigration", "europe", "climate", "health", "institutions", "defense", "digital"]
xl = pd.ExcelFile(ENT / "dictionnaire_thematiques_parlement.xlsx")
themes, termes = [], []
for tid, sheet in zip(THEME_IDS, xl.sheet_names):
    themes.append(dict(theme_id=tid, libelle=sheet[3:], numero=int(sheet[:2])))
    t = pd.read_excel(xl, sheet_name=sheet, header=2)
    t.columns = ["numero", "fr", "en", "it", "type_terme", "polysemique"]
    for r in t.dropna(subset=["fr"]).itertuples():
        termes.append(dict(terme_id=f"{tid}-{int(r.numero):02d}", theme_id=tid, terme_fr=r.fr, terme_en=r.en,
                           terme_it=r.it, type_terme=r.type_terme, polysemique=(r.polysemique == "oui")))
theme = pd.DataFrame(themes); terme = pd.DataFrame(termes)
save("Theme", theme); save("TermeThematique", terme)

# ------------------------------------------------------------------ GroupePolitique + PositionDeGroupe (core, from aggregats)
g = agg[agg.niveau == "groupe"].copy()
g["chambre_id"] = g.chambre.map(AGGNAME)
grp = (g.groupby(["chambre_id", "groupe"]).agg(nom_famille=("groupe_nom", "first")).reset_index())
grp["groupe_id"] = grp.chambre_id + "|" + grp.groupe
grp["alias"] = grp.nom_famille.str.extract(r"\(([^)]*)\)")[0].fillna(grp.groupe)
grp = grp.rename(columns={"groupe": "sigle_famille"})[["groupe_id", "chambre_id", "sigle_famille", "nom_famille", "alias"]]
save("GroupePolitique", grp)
pos = g.assign(groupe_id=g.chambre_id + "|" + g.groupe)[["groupe_id", "annee", "camp", "methodes", "n"]]
pos = pos.assign(position_id=pos.groupe_id + "|" + pos.annee.astype(str), camp=pos.camp.fillna("non classé"))
save("PositionDeGroupe", pos[["position_id", "groupe_id", "annee", "camp", "methodes", "n"]])

# ------------------------------------------------------------------ Discours (core, 5 000 objects)
d = con.sql("select * from raw").df()
d["chambre_id"] = d.source
d["n_mots_nrc"] = np.round(np.expm1(d.nrc_hit_count_log)).astype(int)
d["colere_lexicale"] = 100 * d.ctx_negative_high_arousal_fraction  # point de colère = % de mots négatifs très activés

PROC = re.compile(r"(?i)^(la parole est (à|a) |je (mets|vais mettre) aux voix|quel est l'avis|le scrutin est|personne ne demande|"
                  r"je suis saisi|l'amendement .* est (adopté|retiré|défendu)|(il est )?défendu\.?$|même avis|avis (favorable|défavorable)|"
                  r"i call |order[.!]|mr\.? speaker|madam speaker|i ask unanimous consent|i suggest the absence of a quorum|"
                  r"the (question|clerk|chair|yeas|amendment)|without objection|i yield|the senator from|i reserve the balance)")
SPK = re.compile(r"^(Mr|Mrs|Ms|Madam|Miss)\.? [A-Z][A-Za-z'\-]+( of [A-Za-z ]+)?\. ")


def nature(t, n):
    s = t.strip()
    body = SPK.sub("", s)
    if PROC.search(body):
        return "procedure"
    if n <= 5:
        return "reaction"
    return "fond"


d["nature"] = [nature(t, n) for t, n in zip(d.clean_text, d.n_words)]
NAME = re.compile(r"\b(M\.|Mme|Mr\.?|Mrs\.?|Ms\.?|Madam|MM\.)\s+(le |la )?([A-ZÉÈ][\w'\-]+)(\s[A-ZÉÈ][\w'\-]+)?")
d["texte_expurge"] = [NAME.sub(lambda m: m.group(1) + " [élu]" if not m.group(2) else m.group(0), SPK.sub("[orateur]. ", t))
                      for t in d.clean_text]

# theme tagging: whole-word match of the dictionary term in the text language
LANG_COL = {"fr": "terme_fr", "en": "terme_en", "it": "terme_it"}
lang = chambre.set_index("chambre_id").langue_texte.to_dict()
pats = {}
for l, col in LANG_COL.items():
    pats[l] = [(r.terme_id, r.theme_id, r.polysemique, re.compile(r"(?<!\w)" + re.escape(str(getattr(r, col)).lower()) + r"(?!\w)"))
               for r in terme.itertuples() if isinstance(getattr(r, col), str)]
hits = []
for r in d[["id", "chambre_id", "norm_text"]].itertuples():
    for tid, th, poly, p in pats[lang[r.chambre_id]]:
        k = len(p.findall(r.norm_text))
        if k:
            hits.append(dict(discours_id=r.id, terme_id=tid, theme_id=th, polysemique=poly, occurrences=k))
hits = pd.DataFrame(hits)
score = (hits.assign(fort=~hits.polysemique).groupby(["discours_id", "theme_id"])
         .agg(occ=("occurrences", "sum"), fort=("fort", "any"), n=("terme_id", "count")).reset_index())
score = score[(score.fort) | (score.n >= 2)]
best = score.sort_values(["discours_id", "occ"], ascending=[True, False]).drop_duplicates("discours_id")
d = d.merge(best[["discours_id", "theme_id"]].rename(columns={"discours_id": "id", "theme_id": "theme_principal_id"}), on="id", how="left")
d.loc[d.nature != "fond", "theme_principal_id"] = None  # thème seulement pour la parole de fond

# group reactions in brackets: "(Applaudissements sur les bancs du groupe UMP.)"
alias = {}
for r in grp.itertuples():
    for a in re.split(r",\s*", r.alias):
        alias[(r.chambre_id, a.strip().upper())] = r.groupe_id
REAC = re.compile(r"\((Applaudissements|Exclamations|Protestations|Murmures|Rires)[^)]*?bancs?[^)]*\)", re.I)
reac = []
for r in d[["id", "chambre_id", "clean_text"]].itertuples():
    for m in REAC.finditer(r.clean_text):
        for sig in re.findall(r"\b[A-Z][A-Z\-]{1,6}\b", m.group(0)):
            gid = alias.get((r.chambre_id, sig))
            if gid:
                reac.append(dict(discours_id=r.id, groupe_id=gid, type_reaction=m.group(1).lower()))
reac = pd.DataFrame(reac, columns=["discours_id", "groupe_id", "type_reaction"]).drop_duplicates()
reac["reaction_id"] = reac.discours_id.astype(str) + "|" + reac.groupe_id + "|" + reac.type_reaction
save("ReactionDeGroupe", reac)
app = reac[reac.type_reaction == "applaudissements"].groupby("discours_id").groupe_id.agg(list)
d["groupe_attribue_id"] = d.id.map(lambda i: app[i][0] if i in app.index and len(app[i]) == 1 else None)
d["methode_groupe"] = np.where(d.groupe_attribue_id.notna(), "applaudissements d'un seul groupe", None)

# ------------------------------------------------------------------ ML: model, version, training set, predictions, evaluations
FAM = feat.set_index("Nom exact de colonne")["Famille"].to_dict()
INPUT_FAMILIES = ["A", "D", "F", "G"]  # sans B (NRC) ni H (ctx): mêmes mots que la cible, fuite (results.json q1_family_r2)
X_COLS = [c for c in d.columns if FAM.get(c) in INPUT_FAMILIES and pd.api.types.is_numeric_dtype(d[c])]
lab = d[d.n_mots_nrc > 0].copy()  # sans mot NRC la cible n'existe pas
ids_train = sorted(lab.id.tolist())
ts_hash = hashlib.sha256(",".join(map(str, ids_train)).encode()).hexdigest()[:12]
VERSION = f"va-ridge-1-{ts_hash}"
X = lab[X_COLS].fillna(0).to_numpy(); oof = {}
for tgt in ["nrc_V_mean", "nrc_A_mean"]:
    y = lab[tgt].to_numpy(); pred = np.zeros_like(y)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 12))).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    oof[tgt] = pred
lab["valence_predite"], lab["arousal_predit"] = oof["nrc_V_mean"], oof["nrc_A_mean"]
BINS = [0, 3, 10, 30, 100, 10**9]; BLAB = ["1-3", "4-10", "11-30", "31-100", "100+"]
lab["tranche_nrc"] = pd.cut(lab.n_mots_nrc, BINS, labels=BLAB).astype(str)
rm = lab.groupby("tranche_nrc").apply(lambda x: pd.Series({
    "rmse_v": float(np.sqrt(np.mean((x.valence_predite - x.nrc_V_mean) ** 2))),
    "rmse_a": float(np.sqrt(np.mean((x.arousal_predit - x.nrc_A_mean) ** 2)))}), include_groups=False)
lab = lab.join(rm, on="tranche_nrc")
d = d.merge(lab[["id", "valence_predite", "arousal_predit", "rmse_v", "rmse_a", "tranche_nrc"]], on="id", how="left")
d = d.rename(columns={"rmse_v": "incertitude_valence", "rmse_a": "incertitude_arousal"})
d["version_modele_id"] = np.where(d.valence_predite.notna(), VERSION, None)
d["version_mesure_colere_id"] = "colere-nrc-regle-1"

modele = pd.DataFrame([
    dict(modele_id="valence_arousal_texte", nom="Valence et arousal d'un discours",
         probleme="Prédire valence et arousal (échelle NRC VAD, 0 à 1) d'un discours à partir de variables qui n'utilisent pas le lexique NRC",
         metrique_de_reference="R² hors échantillon (validation croisée 5 plis)", seuil_production=0.5, type_modele="apprentissage"),
    dict(modele_id="colere_lexicale", nom="Colère lexicale d'un discours",
         probleme="Part des mots NRC à valence < 0,4 et arousal > 0,6 (ctx_negative_high_arousal_fraction), en points",
         metrique_de_reference="aucune (règle déterministe)", seuil_production=None, type_modele="règle")])
save("ModeleML", modele)
version = pd.DataFrame([
    dict(version_id=VERSION, modele_id="valence_arousal_texte", algorithme="Ridge (alpha par validation croisée) sur variables standardisées",
         familles_entree=",".join(INPUT_FAMILIES), n_variables=len(X_COLS), jeu_entrainement_id=f"js-{ts_hash}",
         statut="staging", date_creation="2026-11-29",
         note="Version 1, entraînée sur l'échantillon de 5 000 discours. Reste en staging : R² arousal < seuil 0,5 au Royaume-Uni et aux États-Unis"),
    dict(version_id="pipeline-eda-v2-q1", modele_id="valence_arousal_texte", algorithme="référence de la pipeline (results.json q1, 300 000 lignes)",
         familles_entree="A,D,F,G (et H pour la ligne « H ctx seul »)", n_variables=None, jeu_entrainement_id="js-pipeline-q1",
         statut="référence", date_creation=None, note="Évaluations importées de results.json, non recalculées"),
    dict(version_id="colere-nrc-regle-1", modele_id="colere_lexicale", algorithme="règle NRC VAD : V<0,4 et A>0,6, divisé par le nombre de mots NRC",
         familles_entree="H", n_variables=1, jeu_entrainement_id=None, statut="production", date_creation=None,
         note="Dictionnaire des variables, ligne 251")])
save("VersionDeModele", version)
jeux = pd.DataFrame([
    dict(jeu_id=f"js-{ts_hash}", definition="discours de l'échantillon avec au moins un mot NRC; cible nrc_V_mean et nrc_A_mean",
         n_discours=len(ids_train), empreinte=ts_hash, exclusions="aucune correction humaine à ce jour"),
    dict(jeu_id="js-pipeline-q1", definition="tirage de 300 000 lignes du train de la pipeline (results.json q1_sample)",
         n_discours=eda["q1_sample"], empreinte=None, exclusions=None)])
save("JeuEntrainement", jeux)
save("AppartenanceJeu", pd.DataFrame({"jeu_id": f"js-{ts_hash}", "discours_id": ids_train}))
pr = lab[["id", "valence_predite", "arousal_predit", "rmse_v", "rmse_a"]].rename(columns={"id": "discours_id", "rmse_v": "incertitude_valence", "rmse_a": "incertitude_arousal"})
pr.insert(0, "prediction_id", pr.discours_id.astype(str) + "|" + VERSION); pr["version_id"] = VERSION
pr["mode"] = "hors échantillon (validation croisée)"
save("Prediction", pr)


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


ev = []
for seg_col, setname in [(None, "global"), ("chambre_id", "par_chambre"), ("tranche_nrc", "par_tranche_mots_nrc")]:
    groups = [("tout", lab)] if seg_col is None else list(lab.groupby(seg_col))
    for seg, x in groups:
        for tgt, p, nm in [("nrc_V_mean", "valence_predite", "valence"), ("nrc_A_mean", "arousal_predit", "arousal")]:
            ev.append(dict(evaluation_id=f"{VERSION}|{setname}|{seg}|{nm}", version_id=VERSION, jeu_evaluation=setname, segment=seg,
                           cible=nm, r2=r2(x[tgt].to_numpy(), x[p].to_numpy()),
                           rmse=float(np.sqrt(np.mean((x[tgt] - x[p]) ** 2))), n=len(x)))
for nm, key in [("valence", "nrc_V_mean"), ("arousal", "nrc_A_mean")]:
    for seg, v in eda[f"q1_r2_by_src_{key}"].items():
        ev.append(dict(evaluation_id=f"pipeline-eda-v2-q1|par_chambre|{seg}|{nm}", version_id="pipeline-eda-v2-q1",
                       jeu_evaluation="par_chambre", segment=seg, cible=nm, r2=v, rmse=None, n=None))
    for seg, v in eda[f"q1_r2_by_bin_{key}"].items():
        ev.append(dict(evaluation_id=f"pipeline-eda-v2-q1|par_tranche_mots_nrc|{seg}|{nm}", version_id="pipeline-eda-v2-q1",
                       jeu_evaluation="par_tranche_mots_nrc", segment=seg, cible=nm, r2=v, rmse=eda[f"q1_rmse_by_bin_{key}"][seg], n=None))
    for fam, v in eda["q1_family_r2"][key].items():
        ev.append(dict(evaluation_id=f"pipeline-eda-v2-q1|par_famille|{fam}|{nm}", version_id="pipeline-eda-v2-q1",
                       jeu_evaluation="par_famille_de_variables", segment=fam, cible=nm, r2=v, rmse=None, n=None))
save("Evaluation", pd.DataFrame(ev))
save("CorrectionHumaine", pd.DataFrame(columns=["correction_id", "type_correction", "discours_id", "version_id", "tendance_id",
                                                 "verdict", "valence_jugee", "arousal_jugee", "motif", "auteur", "horodatage"]))

KEEP = ["id", "chambre_id", "date", "year", "n_words", "is_video", "nature", "theme_principal_id", "groupe_attribue_id", "methode_groupe",
        "texte_expurge", "clean_text", "colere_lexicale", "version_mesure_colere_id", "n_mots_nrc", "valence_predite", "arousal_predit",
        "incertitude_valence", "incertitude_arousal", "version_modele_id"]
discours = d[KEEP + X_COLS].rename(columns={"id": "discours_id", "year": "annee", "n_words": "n_mots", "is_video": "est_video", "clean_text": "texte_integral"})
save("Discours", discours)
save("MentionDeTerme", hits[["discours_id", "terme_id", "occurrences"]])

# ------------------------------------------------------------------ CelluleDeTension (derived, interface MesureTracable)
fond = discours[discours.nature == "fond"].copy()
fond["th"] = fond.theme_principal_id.fillna("sans_theme")
con.register("fond", fond)
CELL_SQL = """
  select chambre_id || '|' || {th} || '|' || annee || '|tous|echantillon' as cellule_id, chambre_id, {th} theme_id, annee,
         null as groupe_id, null as camp, 'échantillon 5000' perimetre, count(*) n_discours,
         avg(colere_lexicale) colere, 1.96*stddev_samp(colere_lexicale)/sqrt(count(*)) colere_ic95,
         avg(valence_predite) valence_moyenne, avg(arousal_predit) arousal_moyen,
         any_value(version_modele_id) version_modele_id, 'colere-nrc-regle-1' version_mesure_colere_id
  from fond group by all"""
cells = pd.concat([con.sql(CELL_SQL.format(th="th")).df(), con.sql(CELL_SQL.format(th="'tous'")).df()], ignore_index=True)
cells["fiable"] = np.where(cells.n_discours >= 30, "oui", "faible effectif")
a = agg.copy(); a["chambre_id"] = a.chambre.map(AGGNAME)
a["groupe_id"] = np.where(a.niveau == "groupe", a.chambre_id + "|" + a.groupe, None)
full = pd.DataFrame(dict(
    cellule_id=a.chambre_id + "|tous|" + a.annee.astype(str) + "|" + a.groupe + "|corpus", chambre_id=a.chambre_id, theme_id="tous",
    annee=a.annee, groupe_id=a.groupe_id, camp=a.camp, perimetre="corpus complet (" + a.methodes + ")", n_discours=a.n,
    colere=a.colere, colere_ic95=a.colere_ic, valence_moyenne=a.valence, arousal_moyen=a.arousal,
    version_modele_id="cibles du corpus (pipeline)", version_mesure_colere_id="colere-nrc-regle-1", fiable=a.fiable))
cellule = pd.concat([cells, full], ignore_index=True)
save("CelluleDeTension", cellule)
memb = con.sql("""select chambre_id || '|' || th || '|' || annee || '|tous|echantillon' cellule_id, discours_id from fond
                  union all select chambre_id || '|tous|' || annee || '|tous|echantillon', discours_id from fond""").df()
save("ComposeCellule", memb)

# ------------------------------------------------------------------ proof: primary keys unique, foreign keys resolve
PK = {"Chambre": "chambre_id", "Theme": "theme_id", "TermeThematique": "terme_id", "GroupePolitique": "groupe_id", "PositionDeGroupe": "position_id",
      "ReactionDeGroupe": "reaction_id", "Discours": "discours_id", "CelluleDeTension": "cellule_id", "Prediction": "prediction_id",
      "Evaluation": "evaluation_id", "VersionDeModele": "version_id", "ModeleML": "modele_id", "JeuEntrainement": "jeu_id"}
for t, k in PK.items():
    n, u = con.sql(f'select count(*), count(distinct "{k}") from "{t}"').fetchall()[0]
    assert n == u, f"clé primaire non unique : {t}.{k} ({n} lignes, {u} valeurs)"
orphan = con.sql("""select count(*) from ComposeCellule c left join CelluleDeTension x using (cellule_id) where x.cellule_id is null""").fetchall()[0][0]
assert orphan == 0, "lien ComposeCellule vers une cellule absente"

# ------------------------------------------------------------------ Tendance, RuptureDeFormat (derived)
T = []
for key, v in trends["trends"].items():
    ch, win = key.split("|")
    T.append(dict(tendance_id=f"{ch}|tous|{win}", chambre_id=ch, theme_id="tous", fenetre=win, n_discours=v["n"],
                  pente_colere_decennie=100 * 10 * v["g"][0], pente_colere_ic95=100 * 10 * 1.96 * v["g"][1], q_colere=None,
                  colere_moyenne=100 * v["g"][2], pente_attention_decennie=None, pente_attention_ic95=None, q_attention=None,
                  source="trends.json", statut="à statuer"))
for h in (pro or {}).get("horizon", []):
    T.append(dict(tendance_id=f"{h['source']}|{h['theme']}|{h['window']}", chambre_id=h["source"], theme_id=h["theme"], fenetre=h["window"],
                  n_discours=h["n"], pente_colere_decennie=h["anger_slope"], pente_colere_ic95=h["anger_ci"], q_colere=h["anger_q"],
                  colere_moyenne=h["anger_mean"], pente_attention_decennie=h["att_slope"], pente_attention_ic95=h["att_ci"],
                  q_attention=h["att_q"], source="prospective/results.json", statut="à statuer"))
tend = pd.DataFrame(T)
tend["sens_colere"] = np.select([(tend.q_colere < .05) & (tend.pente_colere_decennie > 0), (tend.q_colere < .05) & (tend.pente_colere_decennie < 0)], ["monte", "baisse"], "stable ou non significatif")
tend["sens_attention"] = np.select([(tend.q_attention < .05) & (tend.pente_attention_decennie > 0), (tend.q_attention < .05) & (tend.pente_attention_decennie < 0)], ["monte", "baisse"], "stable ou non significatif")
save("Tendance", tend)
rup = pd.DataFrame(trends["breaks"]).rename(columns={"source": "chambre_id", "year": "annee", "marker": "marqueur", "before": "frequence_avant", "after": "frequence_apres"})
rup.insert(0, "rupture_id", rup.chambre_id + "|" + rup.annee.astype(str) + "|" + rup.marqueur)
save("RuptureDeFormat", rup)


def years(w):
    return (2008, 2019) if w == "2008-2019" else (0, 9999)


tr = [dict(tendance_id=t.tendance_id, rupture_id=r.rupture_id) for t in tend.itertuples() for r in rup.itertuples()
      if r.chambre_id == t.chambre_id and years(t.fenetre)[0] <= r.annee <= years(t.fenetre)[1]]
save("RuptureDansFenetre", pd.DataFrame(tr))

# ------------------------------------------------------------------ Evenement, EffetMesure, TestDeDiffusion (derived)
DATES = {"11 septembre (sept. 2001)": "2001-09-11", "crise financière (sept. 2008)": "2008-09-15", "vote du Brexit (juin 2016)": "2016-06-23",
         "Covid (mars 2020)": "2020-03-17", "loi immigration (déc. 2023)": "2023-12-19", "juin 2022 (Assemblée sans majorité)": "2022-06-19",
         "juin 2017 (nouvelle législature)": "2017-06-18", "juin 2012 (nouvelle législature)": "2012-06-17", "mars 2020 (Covid)": "2020-03-17"}
ev_names = sorted({k.split("|")[0] for k in trends["events"]} | set(trends["did"]))
evt = pd.DataFrame([dict(evenement_id=re.sub(r"\W+", "_", n.lower()).strip("_"), libelle=n, date=DATES.get(n)) for n in ev_names])
save("Evenement", evt)
EID = dict(zip(evt.libelle, evt.evenement_id))
E = []
for k, v in trends["events"].items():
    n, ch = k.split("|")
    E.append(dict(effet_id=f"avant_apres|{EID[n]}|{ch}", type_effet="avant/après un événement", evenement_id=EID[n], chambre_id=ch,
                  estimation_points=100 * v["diff"], ic95_points=100 * v["ci"], n_discours=v["nb"] + v["na"], source="trends.json events"))
for n, v in trends["did"].items():
    E.append(dict(effet_id=f"double_difference|{EID[n]}|assemblee", type_effet="double différence Assemblée moins Sénat", evenement_id=EID[n],
                  chambre_id="assemblee", estimation_points=100 * v["g"][0], ic95_points=100 * 1.96 * v["g"][1], n_discours=v["n"], source="trends.json did"))
if pro:
    s = pro["scenarios"]
    E += [dict(effet_id="double_difference|juin2022|prospective", type_effet="double différence Assemblée moins Sénat", evenement_id=EID["juin 2022 (Assemblée sans majorité)"],
               chambre_id="assemblee", estimation_points=s["did_juin2022"][0], ic95_points=s["did_juin2022"][1], n_discours=None, source="prospective scenarios.did_juin2022"),
          dict(effet_id="double_difference|juin2017|prospective", type_effet="double différence Assemblée moins Sénat", evenement_id=EID["juin 2017 (nouvelle législature)"],
               chambre_id="assemblee", estimation_points=s["did_juin2017"][0], ic95_points=s["did_juin2017"][1], n_discours=None, source="prospective scenarios.did_juin2017"),
          dict(effet_id="changement_de_camp|opposition", type_effet="groupe passé dans l'opposition", evenement_id=None, chambre_id="assemblee",
               estimation_points=s["opposition"]["effet_opp"], ic95_points=s["opposition"]["ic"], n_discours=s["opposition"]["n"], source="prospective scenarios.opposition"),
          dict(effet_id="changement_de_camp|opposition_robuste", type_effet="groupe passé dans l'opposition, sans réactions hostiles", evenement_id=None, chambre_id="assemblee",
               estimation_points=s["opposition_robuste"]["effet_opp"], ic95_points=s["opposition_robuste"]["ic"], n_discours=s["opposition_robuste"]["n"], source="prospective scenarios.opposition_robuste"),
          dict(effet_id="pente_ecart|juin2022", type_effet="pente de l'écart Assemblée moins Sénat après juin 2022, par an", evenement_id=EID["juin 2022 (Assemblée sans majorité)"],
               chambre_id="assemblee", estimation_points=pro["juin2022_pente_ecart_par_an"][0], ic95_points=pro["juin2022_pente_ecart_par_an"][1], n_discours=None, source="prospective juin2022_pente_ecart_par_an")]
for k, v in trends["decomp"].items():
    ch, per = k.split("|")
    E.append(dict(effet_id=f"decomposition|{ch}|{per}", type_effet="variation entre périodes, part due au fond (hors composition)", evenement_id=None,
                  chambre_id=ch, estimation_points=100 * v["within"], ic95_points=None, n_discours=v["nA"] + v["nB"], source="trends.json decomp"))
effet = pd.DataFrame(E)
save("EffetMesure", effet)
if pro:
    dt = pd.DataFrame(pro["diffusion"]["tests"])
    dt = pd.DataFrame(dict(test_id=dt.theme + "|" + dt.metric + "|" + dt.a + "|" + dt.b + "|" + dt.period, chambre_a_id=dt.a, chambre_b_id=dt.b,
                           theme_id=dt.theme.replace("all", "tous"), indicateur=dt.metric.map({"anger": "colère", "att": "attention"}), pas=dt.period.map({"M": "mois", "Q": "trimestre"}),
                           decalage_avance=dt.lead_lag, correlation_meilleure=dt.r_best, ic_bas=dt.ci.str[0], ic_haut=dt.ci.str[1],
                           q_simultane=dt.q, q_avance=dt.q_lead, n_periodes=dt.n))
    dt["avance_significative"] = dt.q_avance < .05
    save("TestDeDiffusion", dt)

# ------------------------------------------------------------------ use case objects (created by actions; seeded where the pipeline proposes them)
SC = []
if pro:
    for k, v in pro["scenarios"]["cas"].items():
        e = v["effet_pt"]
        SC.append(dict(scenario_id=k, hypothese=v["hyp"], effet_bas=e[0], effet_central=e[1], effet_haut=e[2], horizon="2027",
                       statut="proposé par la pipeline", auteur="pipeline prospective"))
save("Scenario", pd.DataFrame(SC))
sup = {"A_sans_majorite": ["double_difference|juin2022|prospective"], "B_majorite_retrouvee": ["double_difference|juin2022|prospective", "double_difference|juin2017|prospective"],
       "C_groupe_passe_opposition": ["changement_de_camp|opposition", "changement_de_camp|opposition_robuste"], "D_persistance_deux_ans": ["pente_ecart|juin2022"]}
save("ScenarioAppuiEffet", pd.DataFrame([dict(scenario_id=s, effet_id=e) for s, l in sup.items() for e in l if pro]))
for name, cols in {"ProgrammeSemestriel": ["programme_id", "semestre", "statut"],
                   "InscriptionAuProgramme": ["inscription_id", "programme_id", "theme_id", "chambres", "motif", "auteur", "horodatage"],
                   "NoteAuMinistre": ["note_id", "titre", "statut", "auteur", "horodatage_soumission", "valideur", "horodatage_validation"],
                   "Constat": ["constat_id", "note_id", "section", "texte", "auteur"],
                   "AvisAmbassade": ["avis_id", "constat_id", "chambre_id", "verdict", "commentaire", "auteur", "horodatage"]}.items():
    save(name, pd.DataFrame(columns=cols))

for t, k in {"Tendance": "tendance_id", "RuptureDeFormat": "rupture_id", "Evenement": "evenement_id", "EffetMesure": "effet_id",
             "TestDeDiffusion": "test_id", "Scenario": "scenario_id"}.items():
    if t in COUNTS:
        n, u = con.sql(f'select count(*), count(distinct "{k}") from "{t}"').fetchall()[0]
        assert n == u, f"clé primaire non unique : {t}.{k} ({n} lignes, {u} valeurs)"
json.dump(dict(comptes=COUNTS, version_modele=VERSION, n_variables_entree=len(X_COLS)), open(OUT / "comptes.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(COUNTS, indent=1))
print("version", VERSION, "variables", len(X_COLS))
print(pd.DataFrame(ev).query("version_id == @VERSION and jeu_evaluation != 'par_tranche_mots_nrc'")[["jeu_evaluation", "segment", "cible", "r2", "rmse", "n"]].to_string())
print(discours.groupby(["chambre_id", "nature"]).size().unstack())
print(discours.theme_principal_id.value_counts(dropna=False))
print("groupes attribués", discours.groupe_attribue_id.notna().sum())
