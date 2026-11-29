# Cas d'usage validé par Magloire le 29/11/2026 (format Palantir « use case overview »)

## Résumé
Le centre d'analyse, de prévision et de stratégie (CAPS) du ministère de l'Europe et des Affaires étrangères doit anticiper les tendances politiques des démocraties partenaires. Aujourd'hui : presse, notes des ambassades, indicateurs annuels, sans mesure comparable des débats parlementaires. L'outil mesure, sur quinze ans et dans cinq chambres (Assemblée nationale, Sénat, Chambre des communes, Congrès américain, Chambre des députés italienne), la tension émotionnelle des débats par thème, par groupe (quand le texte le dit) et par configuration politique, sur une même échelle, traçable jusqu'à la phrase. Le prospectiviste en tire tendances, thèmes qui montent et scénarios chiffrés. Ce n'est PAS une alerte précoce : les tests ont montré que la tension n'annonce ni les crises, ni les marchés, ni le sort des textes, et ne devance pas la presse.

## Décisions
- Finale (chef du CAPS, puis cabinet du ministre) : quels pays, thèmes et scénarios inscrire au programme de prospective du semestre ; quoi mettre dans la note au ministre.
- Intermédiaires : le prospectiviste choisit les thèmes à creuser parmi ceux qui montent ; retient ou écarte une tendance (vrai mouvement ou changement de format des comptes rendus) ; formule les scénarios conditionnels et leurs hypothèses ; le rédacteur politique d'une ambassade confirme ou nuance pour son pays.

## Parties prenantes
Prospectiviste et chef du CAPS ; cabinet du ministre ; sections politiques des ambassades ; délégué à la protection des données (agrégats seulement, jamais un élu nommé).

## Exigences fonctionnelles ([utilisateur] [interface] [décision] [éléments] [action])
1. Le prospectiviste, depuis un tableau des thèmes classés par tendance de tension et d'attention par parlement, décide quels thèmes mettre au programme à partir des pentes sur quinze ans, des marges d'erreur et des thèmes qui montent dans plusieurs pays, puis inscrit les thèmes au programme du semestre.
2. Le prospectiviste, depuis une vue comparée des trajectoires des cinq chambres, décide si la France suit le chemin des États-Unis ou du Royaume-Uni à partir des courbes sur la même échelle, de la persistance des chocs et des décalages entre pays, puis rédige la section « tendances » de la note.
3. Le prospectiviste, depuis un écran de scénarios, décide quelles hypothèses retenir pour 2027 (majorité absolue ou non, alternance) à partir des effets mesurés de chaque configuration (saut après la perte de majorité de juin 2022 ; +0,40 point de colère pour un groupe passé dans l'opposition), puis écrit les scénarios chiffrés avec leurs hypothèses.
4. Le chef du CAPS, depuis le projet de note, décide de la transmettre au cabinet à partir des constats, marges d'erreur et phrases sources, puis valide l'envoi.

## Indicateurs
Pays et thèmes couverts à effort égal ; 100 % des chiffres renvoyés à une phrase source ; tendances confirmées ensuite par les ambassades ; délai de production d'une note comparative.

## Vie privée et libertés
Comptes rendus publics ; agrégats par chambre, thème, période, groupe ; jamais un élu nommé ; relecture humaine avant toute note.

## Ce que produit la pipeline (seule source de données autorisée : nos données)
- Unité : un discours (prise de parole) d'un compte rendu officiel : id, date, chambre, texte, 214 variables (longueur, style, lexique NRC VAD valence/arousal/dominance sur traduction anglaise, contexte émotionnel ctx_* dont `ctx_negative_high_arousal_fraction` = proxy de colère, GloVe 50 dimensions, pronoms, négations) ; dictionnaire `Features_dictionary_EN_FR.xlsx`.
- Deux scores prédits par discours : valence et arousal (cibles du concours).
- Étiquettes : parole de fond ou procédure (présidence, formules, réactions), thème (10 thèmes, `dictionnaire_thematiques_parlement.xlsx`), groupe politique quand le texte le dit (Italie ~60 % des lignes 2018-2022, France < 3 %).
- Agrégats par chambre, thème, semaine ou mois, groupe ; chocs = écart à l'historique ; statut gouvernement/opposition des groupes par législature.
- Fichiers fournis : `discours_echantillon_5000.csv` (5 000 discours tirés au hasard du train), `aggregats_groupe_annee_chambre.csv`, `trends.json`, `results.json` (EDA), et si présent `~/Downloads/hackathon/eda-v2/prospective/results.json` (tests prospectifs : diffusion entre pays, persistance, thèmes qui montent, scénarios 2027, marqueurs d'IA générative).

## Exigence ajoutée le 29/11/2026 : le modèle est ontologique
Le modèle d'apprentissage automatique (qui prédit valence et arousal par discours) fait partie de l'ontologie, comme Palantir intègre l'apprentissage automatique dans l'ontologie (Foundry ML, objectifs de modélisation, modèles liés à l'ontologie) :
- ses entrées sont des propriétés d'objets de l'ontologie (le discours, ses variables, son thème, sa chambre), jamais une table à part ;
- ses sorties (valence, arousal, et leur incertitude) sont réécrites dans l'ontologie comme propriétés ou objets, avec la version du modèle qui les a produites ;
- le modèle lui-même, ses versions, ses évaluations et ses jeux d'entraînement sont représentés et reliés ;
- les agrégats (tension par thème, chambre, période, groupe), les tendances et les scénarios sont calculés sur ces sorties, donc traçables jusqu'au discours et à la version du modèle ;
- les corrections humaines (un analyste écarte une tendance due à un changement de format, juge un score faux) passent par des actions qui alimentent l'évaluation et le réentraînement du modèle.
Documentation de référence : ~/Documents/Galahad/Recherche/palantir-foundry-ml/foundry-ml.html et ses sources.
