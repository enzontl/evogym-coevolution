# Growing robots : fond du deck

Page de travail du skill presentations-agence (étape 1, fond avant forme). Source des chiffres : la page Notion « Présentation EvoGym : storyline » (étape 3, 2/12), chemins relatifs au repo.

## Brief

- Oral du 3/12/2026, 10 min + Q&A, à deux (Enzo, Guillaume), en anglais. Jury : prof du cours Deep RL.
- Notation : implémentation 25 %, optimisation 50 %, présentation 25 %. Les consignes demandent : choix de l'algorithme, résultats initiaux, idées d'optimisation et leur justification, expériences, performance finale vs baseline, y compris ce qui n'a pas marché.
- Message en une phrase : **un robot ne s'optimise pas en deux temps ; le corps et le cerveau doivent évoluer ensemble, parce que le meilleur corps dépend du cerveau, et inversement.**
- Style : DA v1 validée le 2/12 (muséum la nuit, tout sombre, néon ; orange #FF6A00 = corps, cyan #00E5FF = cerveau ; Instrument Serif / Instrument Sans / JetBrains Mono ; anneaux BODY / BRAIN). Registre scientifique : chaque slide porte une preuve (figure, clip ou chiffre sourcé), avec recette PPO et seeds en petit.
- Minutage : 16 slides, environ 37 s chacune (galerie des corps ajoutée le 2/12 à la demande d'Enzo).

## Règles de chiffres

- Terrains : distance en voxels (return × 10). Plat : pas jusqu'à l'arrivée et énergie (CoT, plus bas = mieux).
- Moyenne ± écart-type sur 3 seeds (31, 32, 33) sauf mention.
- Une slide ne compare jamais deux recettes PPO sans le dire (le robot fait main fait 9, 18 ou 27 voxels sur les obstacles selon la recette).

## Plan slide par slide

Légende visuel : **existe** = déjà dans figures/, **néon** = figure existante à redessiner dans la DA (fond #04050A, polices projetables), **à rendre** = nouveau rendu avec figures/chrono.py à partir d'un run local, **deck** = dessiné directement dans la slide (SVG ou texte).

Orateur : proposition à valider avec Guillaume (Enzo a fait PPO et les terrains avec RND, Guillaume l'évolution, les terrains et la méthode grotte). **Décidé le 2/12 au soir : Guillaume présente 01 à 08, Enzo 09 à 16** (notes orateur mises à jour).

| # | Titre (affirmation) | Preuve à l'écran | Chiffre héros | Source | Visuel | Orateur |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Growing robots | Chronophoto escalier : champion évolué vs robot fait main | — | figures/07_chrono_stairs.png | existe | Guillaume |
| 2 | Evolution is a learning algorithm, so we built both loops | Deux boucles : varier / sélectionner / hériter = agir / récompense / mise à jour. Question : battre un robot fait main, à cerveau égal ? | — | — | deck (v1 slide 02) | Guillaume |
| 3 | Why PPO | Courbe Pendulum avec et sans normalisation du reward ; 3 raisons en une ligne (actions continues, clipping stable, une recette pour des centaines de corps) | −177 ± 4 vs −601 ± 270 | notebooks/01, figures/01_pendulum_reward_norm.png | néon | Guillaume |
| 4 | Baseline: PPO learns to walk | Taux de réussite pendant l'entraînement, 3 seeds ; ligne « 90 % » | 482k pas pour 90 % de réussite | results/baseline_walker_summary.csv, figures/03_walker_baseline_3seeds.png | néon | Guillaume |
| 5 | Four experiments, one keeper | Barres « pas pour 90 % », 4b en cyan, les autres en gris, points par seed ; une ligne de justification par expérience | −35 % (315k vs 482k) | notebooks/03, figures/04_summary.png | néon | Guillaume |
| 6 | Mutate, train, select, repeat | Boucle Mutate → Train → Score → Select + lignée d'un corps (gen 0 → 2 → 4, voxels mutés surlignés) | 8 robots × 10 générations, 500k pas chacun | evolve.py, evo_config.json, figures/05_champion_lineage.png | néon | Guillaume |
| 7 | On flat ground, evolution beats the engineer | Barres pas et CoT : champion / robot fait main / meilleur aléatoire gen 0 ; les deux corps dessinés | −37 % d'énergie (CoT 244 vs 386) | results/step5_multiseed_summary.csv | néon | Guillaume |
| 8 | Three hard terrains, three walls | Trois arrêts sur image du robot fait main bloqué (escalier, obstacles, grotte) | aucune arrivée ; escalier évolué 15 → 16 voxels en 10 générations | runs/terrain_test_*_s31, runs/evo_upstepper_ppo_best_s31 | à rendre | Guillaume |
| 9 | The reward only pays for moving right | Schéma : reward = progression en x ; sur l'escalier il faut d'abord monter, donc le robot reste sur la 1re marche | — (diagnostic) | analyse des runs escalier | deck | Enzo |
| 10 | Give the brain curiosity | Avant / après pendant l'évolution + validation 3 seeds | 18 → 45 voxels (vs 15 → 16), budget ≈ 32M vs 31M | runs/evo_upstepper_rnd_s31, figures/07_before_after_stairs.png | existe (polices à agrandir) | Enzo |
| 11 | Same body, three seeds, three different robots | Clip du même corps réentraîné 3 fois | 45 voxels pendant l'évolution, puis retourné / 34 / 43 | reval_runs.csv, figures/07_noise_same_body_stairs.mp4 | existe | Enzo |
| 12 | The best body depends on the brain | Pente avant / après : évolué vs fait main sur les obstacles, ancienne et nouvelle recette ; bug de σ en note | classement inversé : 28 vs 18 → 23 vs 27 | results/step6_obstacle_summary.csv, runs/evo_obstacle_rnd_s31/reval | néon (nouveau graphique) | Enzo |
| 13 | In the cave, smaller wins | Le champion de 4 voxels + méthode en une ligne (CPG + MAP-Elites, puis PPO) | −92 % d'énergie, 2,7× plus loin | results/step6_bio_stage2_summary.csv | GIF de Guillaume (rendu clair) ou néon si on récupère son modèle | Enzo |
| 14 | Same algorithm, four terrains, four bodies | Les 4 champions finaux (plat, escalier, obstacles, grotte) dessinés côte à côte, même échelle, grille 5 × 5 | 16 / 14 / 17 / 4 voxels | results/champion_bio_*_body.json | deck (planches SVG, couleurs de chrono.py) | Enzo |
| 15 | The best climber was born on flat ground | Matrice 4×4 corps × terrain, les 2 cases « tremplin » surlignées | escalier : 45 vs 27 voxels ; obstacles : 31 vs 9 | results/step6_bio_specialisation_matrix.csv, figures/06_specialisation_matrix.png | néon | Enzo |
| 16 | Body and brain must be optimised together | Registre de tous les changements (gardés et abandonnés) vs baseline, retour à l'accroche, questions | 6 gardés, 4 abandonnés | toutes les lignes ci-dessus | deck (v1 slide 04 en plus long) | Enzo |

Rythme des formes (pas deux voisines identiques) : photo, schéma, courbe, courbe + chiffre, barres, schéma + lignée, barres, arrêts sur image, schéma, courbe + barres, clip, pente, chiffre + spécimen, galerie de corps, heatmap, registre. Les slides 3 et 4 sont deux courbes : la 4 met le chiffre 482k en héros et la courbe en petit.

## Ce qui reste ouvert

- Grotte : Guillaume a-t-il lancé une évolution directe avec l'ancienne recette ? (slide 8). Sinon, la slide 8 montre le robot fait main seul.
- Grotte : récupérer le modèle du champion chez Guillaume pour un rendu néon (slide 13), sinon on garde son GIF.
- Plat (slide 7) : pas de run local du champion plat, donc pas de clip ; le graphique suffit.
- Répartition des orateurs : décidée (Guillaume 01–08, Enzo 09–16).

## Slides validées

- 10 · Give the brain curiosity : validée par Enzo le 2/12 au soir. Course de l'évolution sur l'escalier (générations 0, 2, 4) + rangée 16 / 45 / re-test 26 vs 58.
- 14 · Same algorithm, four terrains, four bodies : validée par Enzo le 2/12. Modifiée avec son accord le 2/12 au soir (retour de Guillaume) : planches réduites, clip du meilleur robot de chaque terrain sous chaque planche. Version avec clips validée le 2/12 au soir.

## Template (v3, DA v1) · critique, round 1

Rendu : scripts/rendu.py du skill, lint.py sans bloquant (alertes restantes : notes à écrire à l'étape notes).

- Titres seuls : le récit se lit (idée → expériences → murs → curiosité → bruit → grotte → registre).
- Plisser les yeux : un héros par slide (anneaux, barres, −35 %, robots, −92 %), pas de slide vide.
- Défauts restants : la figure avant / après (slide 10) a des polices trop petites pour la projection, à réexporter ; le graphique des 4 expériences laisse un vide en haut ; le registre laisse un vide en bas.
- Rythme : le rapport signale des voisines semblables, mais l'ordre du template n'est pas celui du deck (slides 02, 05, 08, 10, 11, 13, 15) ; à revérifier sur le deck complet.
- Note : 7 / 10 (plafond : figure 10 illisible de loin).

## Deck complet (16 slides) · critique, round 1

Fichiers : `deck.html` (source, polices locales `fonts/`), `growing-robots.html` (export autonome hors ligne, clip intégré, 1,7 Mo ; touches N notes, P vue présentateur, O vue d'ensemble, F plein écran). Le deck est généré par un script à partir de `template.html` ; les chiffres des slides 7, 12 et 15 sont lus dans `results/` et vérifiés par des `assert` (−37 %, 28/18/23/27, 45/27).

- Titres seuls : le récit se lit (idée → PPO → baseline → réglages → évolution → plat → murs → diagnostic → curiosité → bruit → le cerveau change le classement → grotte → galerie → matrice → registre).
- Plisser les yeux : un héros par slide ; les slides 03 et 09 sont les plus légères (graphique Pendulum petit, schéma escalier aéré).
- rendu.py : aucun chevauchement, aucun débordement, aucun texte < 16 px. Les alertes « Rythme » viennent surtout de l'en-tête commun (kicker, titre, anneaux) ; les formes alternent bien (couverture, schéma, liste + graphique, gros chiffre, barres, processus, barres, arrêts sur image, schéma, figure, clip, pente, gros chiffre, galerie, matrice, registre).
- lint.py : 0 bloquant ; 3 alertes d'espace avant « % » restent dans du texte SVG/aria que `--corriger` ne touche pas (sans effet à l'écran).
- Changements par rapport au plan : slide 03 montre l'écart entre seeds (bandes moyenne ± écart-type) au lieu de la courbe, faute de courbe par seed exportée ; slide 04 montre les 3 seeds en points au lieu de la courbe, car ma reconstruction depuis `episodes.csv` ne redonnait pas les valeurs du notebook 02 (452 750 / 526 293 / 468 012), donc on garde les valeurs du notebook.
- Honnêteté : slide 10 dit maintenant que la validation sur 3 seeds profite surtout au robot fait main (58 vs 26 voxels), ce qui prépare la slide 12 ; slide 12 précise que le run nouvelle recette a été lancé après le correctif σ (gen_00 créé à 01:23, correctif ad16d80 à 01:16).
- Défauts restants : au tout début du clip (slide 11) les trois étiquettes de seed se superposent pendant ~1 s ; répartition des orateurs à valider avec Guillaume.
- Note : 8 / 10.

## Retour de Guillaume (vocal du 2/12, 22 h) · round 2

- Demande : intégrer les GIFs d'évolution dans les slides existantes ; montrer les champions là où on voit les types de terrain ; sur l'escalier, montrer les générations qui échouent et celles qui montent ; pas besoin pour tous les terrains.
- Slide 10 : la figure avant / après est remplacée par la course de l'évolution (générations 0, 2, 4, nouvelle recette) ; ligne de chiffres en dessous : ancien cerveau 16 voxels, cerveau curieux 45, re-test 3 seeds 26 contre 58 pour le robot fait main. Aucune génération n'atteint le haut (45 / 69 voxels) : à l'oral, dire « celles qui montent ».
- Slide 14 : clips néon (caméra qui suit le robot, même échelle partout, `figures/chrono.py --follow`) à partir des modèles poussés par Guillaume (`results/models/`, commit 2affafd), seed 33 : plat = champion plat ; escalier = corps né sur le plat (meilleur sur l'escalier) ; obstacles = corps né dans la grotte (meilleur sur les obstacles) ; grotte = champion à 4 voxels.
- Export : 6 clips intégrés, 4,2 Mo, vérifié hors ligne (lecture sur les slides 10, 11, 14).
