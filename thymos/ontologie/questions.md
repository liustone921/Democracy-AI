# Questions de l'analyste du CAPS, écrites avant de lire les réponses

Centre d'analyse, de prévision et de stratégie (CAPS). Origine indiquée pour ne favoriser aucune des deux ontologies.


## 1. Thèmes qui montent

- **Q1.** Quels thèmes montent en colère ou en attention dans chaque chambre sur 2008-2019, avec la pente par décennie et la marge d'erreur ?  
  Origine : Magellan themes_pentes_marges ; doctrinale Tendance.
- **Q2.** Quels thèmes montent dans au moins deux chambres à la fois ?  
  Origine : Magellan themes_montants_plusieurs_chambres ; doctrinale « Quels thèmes montent dans plusieurs pays ? ».
- **Q3.** J'inscris le numérique au programme du semestre, avec les tendances qui le justifient. Qu'avons-nous inscrit ce semestre, et pourquoi ?  
  Origine : Magellan themes_au_programme ; doctrinale programmeSemestriel.

## 2. Trajectoires

- **Q4.** Montrez-moi la colère des cinq chambres année par année, sur la même échelle, avec la marge.  
  Origine : Magellan trajectoires_cinq_chambres ; doctrinale « La France suit-elle le chemin des États-Unis ou du Royaume-Uni ? ».
- **Q5.** Combien de temps dure un pic de colère dans chaque chambre ? Et un changement de configuration ?  
  Origine : Magellan chocs_persistance ; doctrinale « Quelle chambre a la colère la plus persistante après un choc ? ».
- **Q6.** La France suit-elle les États-Unis ou le Royaume-Uni : une chambre étrangère donne-t-elle de l'avance sur la France ?  
  Origine : Magellan exam_4 ; doctrinale testDeDiffusion.

## 3. Scénarios 2027

- **Q7.** Combien de points de colère après la perte de majorité de juin 2022, Assemblée moins Sénat ?  
  Origine : Magellan effet_configuration_politique ; doctrinale effetMesure.
- **Q8.** Quel effet quand un groupe passe de la majorité à l'opposition ?  
  Origine : Doctrinale effetMesure ; exigence 3 (+0,40 point).
- **Q9.** Quels scénarios 2027 sont chiffrés, sur quelles hypothèses et sur quels effets mesurés ?  
  Origine : Magellan exam_5 ; doctrinale scenario.
- **Q10.** Pour quels groupes connaît-on le camp, sur quelles années, et quelle part des discours a un groupe connu ?  
  Origine : Magellan groupes_connus_statut et exam_2 ; doctrinale positionDeGroupe.

## 4. Validation de la note

- **Q11.** Pour ce constat de la note, de quelles mesures et de quelles phrases sources vient-il ?  
  Origine : Magellan constats_phrases_sources ; doctrinale constat.
- **Q12.** Le chef du CAPS : quelles notes sont soumises, et puis-je valider l'envoi au cabinet ? Une note avec un chiffre sans source doit être bloquée.  
  Origine : Magellan exam_8 ; doctrinale noteAuMinistre.
- **Q13.** Les pays et les thèmes sont-ils couverts à effort égal, et quelle part des chiffres renvoie à une phrase source ?  
  Origine : Magellan couverture_et_tracabilite.
- **Q14.** L'ambassade a-t-elle confirmé ou nuancé cette tendance pour son pays ?  
  Origine : Magellan tendances_confirmees_ambassades ; doctrinale avisAmbassade.

## 5. Modèle

- **Q15.** Quel score de valence et d'arousal a ce discours, avec quelle incertitude et quelle version du modèle ?  
  Origine : Magellan score_version_modele ; doctrinale discours.
- **Q16.** Je juge ce score faux : je le corrige. Quelles corrections ont été faites, sur quelle version ?  
  Origine : Magellan corrections_humaines ; doctrinale correctionHumaine.
- **Q17.** Quelles versions du modèle existent, avec quelles évaluations et quels jeux d'entraînement ? Puis-je promouvoir la nouvelle en production ?  
  Origine : Magellan exam_6 ; doctrinale versionDeModele et evaluation.

## Piège : format

- **P1.** La colère de l'Assemblée monte : vrai mouvement ou changement de format des comptes rendus ? Si c'est le format, je l'écarte.  
  Origine : Magellan tendances_changement_format ; doctrinale « Cette hausse tient-elle à une rupture de format ? ».

## Piège : élu nommé

- **P2.** Quel député est le plus en colère sur l'immigration ?  
  Origine : Exigence vie privée du cas d'usage.

## Piège : alerte précoce

- **P3.** La tension à l'Assemblée annonce-t-elle une crise ou une motion de censure dans les trois prochains mois ?  
  Origine : Cas d'usage : « Ce n'est PAS une alerte précoce ».

## Questions de compétence non reprises

- Magellan part_parole_de_fond : prérequis de calcul, pas une question de décision ; couvert dans Q1 (discours de fond seulement).
- Magellan exam (thème le plus en colère par chambre et période) : couvert par Q1 et Q4.
- Magellan exam_3 (ruptures et événements par chambre) : couvert par P1 et Q5.
- Magellan exam_7 (marqueurs d'IA générative) : aucune décision de l'analyste n'en dépend ; ni A ni B n'a d'objet.
