# Thymos prototype v2: gestures and the Galahad V2 route each one needs

Route contract: the Galahad V2 HTTP contract as recorded on 2026-08-14 (`/api/query` with Starlark, `/api/action/{api_name}`, `/simulate`, `/preview`, `/api/batch/{id}/approve`, `/api/chat`). It was not re-checked against a live `/openapi.json` today.
- "exists" means the generic route exists in V2.
- "absent" means the Thymos action type or object type must still be declared in a Thymos use case. No Thymos object exists in V2 today.

In the prototype, every write is local state (`localStorage` key `thymos-ai-v2`). It writes an object to `ST.objects` and a row to the action log (who, when, parameters, effect).

| Screen | Gesture | Object created | Galahad V2 route | Route | Action type |
|---|---|---|---|---|---|
| all | Read charts, cells, curves | none | `POST /api/query` (Starlark over Chambre, CelluleDeTension, Tendance, Groupe) | exists | object types absent |
| all | Click a point: drawer with figures, source sentences, model version | none | `POST /api/query` (linked Discours, text without names) | exists | object types absent |
| Accueil | One-click decision on a card (same action type as its detail screen), Écarter with an inline reason, Annuler within 10 s | the object of that decision | `POST /api/action/{api_name}`; Annuler = `POST /api/batch/{id}/revert` | exists | absent |
| Accueil, Note | Result line « … par vous, à HH:MM » | none | action log read per object | exists (batches) | absent |
| Verser à l'alerte › Rejouer | Play, speed, scrub | none | `POST /api/query` (monthly sample of speeches, k4 scores) | exists | absent |
| Verser à l'alerte › Rejouer | Marquer cette période | Constat de note | `POST /api/action/ajouterConstat` | exists (generic) | absent |
| Verser à l'alerte | Verser au prochain exercice d'alerte précoce | Signal versé à l'alerte | `POST /api/action/verserAlerte` | exists (generic) | absent |
| Verser à l'alerte | Écarter, with a required reason | Tendance écartée | `POST /api/action/ecarterTendance` (submission criterion: reason not empty) | exists (generic) | absent |
| Retenir un constat › Régime | Retenir « régime durable » | Constat de note | `POST /api/action/ajouterConstat` (the same action type as Groupes and Rejouer, different parameters) | exists (generic) | absent |
| Retenir un constat › Groupes | Year slider, play, click a group | none | `POST /api/query` (group-year aggregates, never a person) | exists | absent |
| Retenir un constat › Groupes | Ajouter le constat à la note | Constat de note | `POST /api/action/ajouterConstat` | exists (generic) | absent |
| Inscrire au programme | Inscrire au programme du semestre | Inscription au programme | `POST /api/action/inscrireTheme` | exists (generic) | absent |
| Retenir une hypothèse | New scenario, show or hide layers | temporary scenario (nothing is written) | `POST /api/action/{api_name}/simulate` | exists | absent |
| Retenir une hypothèse | Enregistrer pour l'équipe | saved scenario | persisted scenario | not confirmed in the contract | absent |
| Retenir une hypothèse | Retenir l'hypothèse | Hypothèse retenue + Constat de note | `POST /api/action/retenirHypothese` | exists (generic) | absent |
| Note (drawer) | Joindre une phrase | Source jointe | `POST /api/action/joindreSource` | exists (generic) | absent |
| Note (drawer) | Retirer un constat | Constat retiré | `POST /api/action/retirerConstat` | exists (generic) | absent |
| Note (drawer) | Valider et transmettre: disabled until 100 % of figures have a source sentence; reason required | Note transmise; effect: cabinet notified | `POST /api/action/transmettreNote` (submission criterion) + `POST /api/batch/{id}/approve` (chef du CAPS) + notification side effect | exists (generic) | absent |
| Coller un texte | Estimer le ton | none | function on the ontology calling k3 (here a local service, `score_server.py`) | absent (no function runtime in the recorded contract) | absent |
| Coller un texte | Ajouter comme pièce à la note, Écarter (reason) | Pièce de note, Texte écarté | `POST /api/action/ajouterPiece`, `/ecarterTexte` | exists (generic) | absent |
| Modèle | Corriger un score | Correction de score (written next to k4, never over it) | `POST /api/action/corrigerScore` | exists (generic) | absent |
| Modèle | Promouvoir la version k4: blocked while one chamber agrees below 0.50 | Promotion de version | `POST /api/action/promouvoirVersion` (submission criterion) + scheduled rebuild | exists (generic) | absent |

## SOURCES: seat counts per group (hemicycle, Retenir un constat › Groupes)

The counts are public facts about groups, never about persons. Each arc's size is the group's seats. Each arc's colour is the group's anger (`eda-v2/partis/aggregats_groupe_annee_chambre.csv`).

**Camera dei deputati, 18th legislature (2018-2022).** Source: https://it.wikipedia.org/wiki/XVIII_legislatura_della_Repubblica_Italiana

| Year in the app | Counts used | Status |
|---|---|---|
| 2018 | M5S 227, Lega 125, PD 112, FI 104, FdI 32, LeU 14, Misto 16 (the other small lists) | Verbatim, but these are the March 2018 **list** counts, not group counts. |
| 2019 | M5S 216, Lega 125, PD 88, FI 97, FdI 35, LeU 12, Misto 27, IV 29 | Read from the page's table « Riepilogo della composizione ». |
| 2020 | M5S 191, Lega 130, PD 92, FI 91, FdI 33, LeU 12, Misto 50, IV 30 | Same table. |
| 2021 | M5S 158, Lega 133, PD 94, FI 79, FdI 37, LeU 12, Misto 66, IV 29, CI 21 | Same table. |
| 2022 | Lega 131, Misto 107, PD 97, M5S 96, FI 68, IpF 49, FdI 40, IV 32, LeU 10 | Verbatim, from the page's infobox (end of legislature). |

The figures for 2019-2021 were read from a summary of that table, not verbatim. They should be checked before any external use.

**Assemblée nationale.**

| Years | Counts used | Source and status |
|---|---|---|
| 2007-2011 | UMP 304, SRC 195, NC 24, GDR 20, non-inscrits 13 | https://fr.wikipedia.org/wiki/XIIIe_législature_de_la_Cinquième_République_française, group table at the end of the legislature. Verbatim. No group count at the start was found. |
| 2012-2013 | SRC 295, UMP 196, UDI 29, ÉCOLO 18, RRDP 15, GDR 15, non-inscrits 9 | https://fr.wikipedia.org/wiki/XIVe_législature_de_la_Cinquième_République_française, « à partir du 1er juillet 2012 ». Read from a summary, not verbatim. |

- Groups with no labelled speeches that year are shown in light grey.
- Groups with fewer than 100 labelled speeches are hatched and marked « effectif faible ».

## SOURCES: home page photo

- File: `img/hemicycle.jpg`. It is 1600 px wide and weighs 243 KB.
- Source: « Panorama de l'hémicycle de l'assemblée nationale » by Richard Ying and Tangui Morlier, licence CC BY-SA 3.0, https://commons.wikimedia.org/wiki/File:Panorama_de_l%27h%C3%A9micycle_de_l%27assembl%C3%A9e_nationale.jpg
- The credit appears on the banner when the mouse is over it.
