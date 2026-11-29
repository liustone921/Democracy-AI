# Thymos : écrans (temps 2), une question, une réponse visuelle, une décision

Règle (Magloire, 29/11/2026) : chaque écran répond VISUELLEMENT à une question pour asseoir une décision. Le graphique est la réponse ; le texte se limite à une légende d'une ligne ; le bouton d'action est la décision. Rien à l'écran qui n'aide pas à décider. Structure Palantir : [utilisateur] [interface] [décision] [éléments de décision] [action]. Style : Linear clair mesuré (kit du temps 1), en-tête Monarch avec le logo Thymos.

| # | Question (en titre) | Réponse visuelle (le graphique) | Question du challenge servie | Décision et action |
|---|---|---|---|---|
| 0 | Synthèse : que décider cette semaine ? | Trois tuiles graphiques (Q1, Q2, Q3) puis la file des décisions ouvertes | Les trois | Ouvrir la décision |
| 1 | La colère monte-t-elle chez nos partenaires ? | Petits multiples des 5 chambres, même échelle, pente par décennie avec marge | Q1 ailleurs qu'aux États-Unis ? Q3 propre aux États-Unis ? | Verser au prochain exercice d'alerte précoce, ou écarter (motif : rupture de format, procédure) |
| 2 | Ce saut est-il un régime durable ou un pic ? | Marche de l'écart Assemblée moins Sénat (+0,39 ± 0,17 depuis juin 2022) à côté des demi-vies des pics (< 1 mois) | Q2 les causes : la configuration du pouvoir | Retenir « régime durable » comme constat de la note |
| 3 | Qui parle avec plus de colère, et pourquoi ? | Haltères gouvernement contre opposition par groupe, bascule de 2012 ; contraste Italie (pas d'effet) | Q2 le statut d'opposition ; Q3 le contraste italien | Ajouter le constat à la note |
| 4 | Quels thèmes inscrire au programme ? | Carte de chaleur thèmes × chambres (attention et colère), thèmes qui montent dans ≥ 3 chambres en tête | Q2 le ton change à thème égal | Inscrire le thème au programme du semestre |
| 5 | Quelles hypothèses pour 2027 ? | Intervalles par scénario (sans majorité ≈ +14 % [5 ; 24] ; groupe en opposition +0,40 ; retour d'une majorité : pas de baisse garantie) | Ce que les causes impliquent | Retenir l'hypothèse pour l'exercice |
| 6 | La note est-elle prête à partir ? | La note : chaque constat avec son mini-graphique et ses phrases sources | Toutes | Valider et transmettre (chef du CAPS) |
| 7 | Peut-on se fier au score ? | Barres d'accord par chambre et version (arousal faible aux Communes et au Congrès) | (qualité de la mesure) | Corriger un score ; promouvoir la version |

Retiré : « Ce que Thymos n'annonce pas » (aucune information pour la décision ; sa place est dans l'article et le livre blanc).
Partout : clic sur un point du graphique → panneau latéral avec les chiffres de la cellule, 3 phrases sources, la version du modèle.
Données : seulement les chiffres réels de eda-v2 (results, trends, prospective, partis) et nuit/ (corrélations).

## Doctrine Palantir relue (29/11, pages lues en entier, dans ~/Documents/Galahad/Recherche/Palantir-workshop-design/)
Source : « What is an operational application? », « Application design best practices », « Component-specific best practices », « Example applications ».
1. Partir de la décision, pas de l'écran ; ne montrer que les objets, liens et propriétés utiles à la décision.
2. Tester l'impact AVANT d'engager : scénario = copie de l'ontologie, on applique des actions, on voit le monde résultant sans rien écrire. → l'écran 5 devient un vrai simulateur : choisir la configuration 2027 (majorité absolue ou non, alternance) et voir la tension attendue par chambre, puis « Retenir l'hypothèse ».
3. L'action est la décision, dans la même application ; règles de soumission (ex. une note ne part que si 100 % des chiffres ont une phrase source).
4. Boucler : chaque action est un objet du journal d'actions, visible par tous, avec effets (prévenir le cabinet à la transmission de la note).
5. Synthèse = modèle « boîte de réception » (Alert Inbox) : la file des décisions à prendre, filtrable, un détail par décision, les actions dessus. Pas un tableau de bord.
6. Mise en page : en F, filtres à gauche, contenu vers la droite ; en-tête de page = plus grand texte ; au plus 10 composants par vue, au plus 5 actions principales dans la navigation, 30 à 40 % de blanc ; une seule zone surélevée (ombre) par page, celle où l'on agit ; panneaux de détail repliables plutôt que fenêtres superposées.
7. Boutons : un seul bouton principal par groupe, à gauche ; couleur selon l'intention (principal bleu = avancer ; succès vert = valider, transmettre ; avertissement ambre = écarter ; danger rouge = supprimer) ; icône qui dit ce qui arrive ; libellé en phrase simple.
8. Listes : toujours le compte dans l'en-tête de section.
9. Vie privée et libertés dans la conception : agrégats seulement, jamais un élu nommé ; point de relecture humaine avant tout envoi.

## Écran 8, ajouté le 29/11 : « Quel est le ton de ce texte ? » (coller un texte, obtenir les scores)
- Question : quel est le ton de ce discours ou de cet extrait (relevé par une ambassade, entendu en séance) ?
- Réponse visuelle : valence et arousal du texte placés sur la distribution de sa chambre (où il se situe : percentile), la colère par phrase en bande colorée le long du texte, les mots qui pèsent le plus surlignés, la version du modèle.
- Décision et action : « Ajouter comme pièce à la note » (le texte rejoint la note avec ses scores et sa version de modèle) ou « Écarter ».
- Technique : le modèle qui tourne sur du texte brut est k3 (sac de mots et paires de mots, ponctuation comprise, appris sur le train) et le lexique natif k1 ; les variables fournies par le concours (lexique sur traduction anglaise, ctx_*) ne peuvent pas être recalculées sur un texte collé. Donc : un petit service local Python (k3 + k1 + intensité k2) appelé par l'écran ; dans Galahad, une fonction sur l'ontologie appelée par l'action. Le score affiché porte la mention « estimation sur texte brut, version k3 », jamais présenté comme le score du concours.
