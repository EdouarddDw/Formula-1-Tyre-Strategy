# Stratégie pneus en Formule 1

Projet S403011, apprentissage automatique. Prédiction du composé chaussé au prochain arrêt, à partir des tours visibles avant une coupure placée entre 30 % et 50 % de la course.

La métrique est le log loss multiclasse. On cherche des probabilités justes, pas seulement la bonne classe. Une probabilité nulle sur la vraie classe coûte environ 9,2 sur cette ligne. Les probabilités sont donc tronquées à \(10^{-4}\) puis renormalisées. Il n'y a pas de pondération de classe : elle déformerait les probabilités.

## Données et cible

95 courses d'entraînement complètes, 92 courses de test coupées. Les deux ensembles ne partagent aucune course. Pour chaque voiture encore en piste, on prédit une loi sur cinq classes, dans cet ordre : `SOFT`, `MEDIUM`, `HARD`, `WET_OR_INTER`, `NONE`.

`NONE` signifie qu'il n'y a plus d'arrêt officiel. `WET_OR_INTER` regroupe intermédiaire et pluie. Les trois composés secs sont relatifs à la course, pas à l'échelle Pirelli C1–C6.

Seules les voitures qui terminent avec une cible connue sont notées. Une voiture abandonnée après la coupure garde une ligne, qui n'est pas scorée. Une voiture abandonnée avant la coupure ne doit pas apparaître. La soumission a exactement les 1 740 identifiants de `sample_submission.csv`.

## Validation

La validation croisée est un `GroupKFold` sur `race_id` : 5 folds, une course n'est jamais à la fois en entraînement et en évaluation. Sur chaque course tenue à l'écart, on tire 5 coupures \(u \sim U(0{,}3,\ 0{,}5)\), en fraction des tours prévus. On ne garde, pour chaque voiture, que le dernier tour visible, et seulement si la cible est connue.

La cible est calculée sur la course complète, puis la course est coupée. L'inverse laisserait croire qu'un arrêt futur est déjà visible.

Le prior uniforme vaut \(\ln 5 = 1{,}609\). Le prior constant ajusté sur la fenêtre de coupure vaut 1,465. La table de transition composé × relais, lissée, vaut 1,289. Tout modèle utile doit passer sous ces deux références.

## Features

Les features sont construites avant la coupure, avec l'information connue à la fin du tour, plus les colonnes oracle `*_Lplus14` fournies par l'énoncé. On n'utilise pas un indicateur de valeur manquante sur ces colonnes : dans l'entraînement, ce trou signifie surtout que la course est déjà finie, ce qui n'arrive pas au moment de la coupure de test.

Le bloc utile encode la stratégie plutôt qu'un tour isolé : progression et tours restants, relais effectif, règle des deux composés secs, dureté Pirelli harmonisée, part du peloton déjà arrêté et composé choisi après l'arrêt, dégradation, pluie et neutralisation à 14 tours, écart derrière pour un arrêt sans perdre de place.

Des colonnes supplémentaires (écart devant, undercut à 1,2 s, arrêt du leader, bascule de pluie) ont été testées sur la même validation. La régression logistique est passée de 0,944 à 0,947, la forêt de 1,043 à 1,048. Elles n'ont pas été gardées. Avec 95 courses, le jeu de features actuel est saturé.

## Modèles

Tous les modèles voient les mêmes folds et les mêmes features. Les arbres n'utilisent pas l'identifiant de circuit ni l'écurie : sur environ 76 courses d'entraînement par fold, ces variables servent à mémoriser une course. La forêt est un sac de forêts tirées au niveau des courses, avec le critère de log loss, puis une calibration de température estimée hors sac.

Le CatBoost résiduel part des logits d'une régression logistique ajustée sur la fenêtre élargie \([0{,}15,\ 0{,}65]\), par validation croisée interne sur les courses. Des arbres symétriques, fortement régularisés, corrigent ce socle uniquement sur la fenêtre officielle \([0{,}30,\ 0{,}50]\).

| Modèle | Log loss CV | Écart-type | Accuracy |
|---|---:|---:|---:|
| Uniforme | 1,609 |  |  |
| Prior (fenêtre de coupure) | 1,465 | 0,129 | 0,347 |
| Transition | 1,289 | 0,156 | 0,497 |
| Random forest | 1,043 | 0,084 | 0,568 |
| XGBoost | 1,038 | 0,151 | 0,585 |
| MLP | 0,969 | 0,087 | 0,619 |
| Régression logistique | 0,944 | 0,063 | 0,624 |
| Ensemble | 0,937 | 0,064 | 0,626 |
| CatBoost résiduel | **0,927** | 0,080 | 0,643 |

Source : `results/results.csv`, runs du 10 au 14 décembre 2026, 5 folds, 5 coupures, mode `laps`.

`HARD` et `NONE` sont les classes les mieux séparées. `WET_OR_INTER` reste rare, environ 3 % des lignes de coupure, et c'est elle qui domine encore le log loss lorsqu'une ligne sèche reçoit une probabilité trop faible sur la pluie.

## Pourquoi l'ensemble est moins bon

L'ensemble mélange quatre familles avec des poids fixes : 0,50 logistique, 0,30 CatBoost résiduel, 0,10 MLP, 0,10 forêt. Les poids ne sont pas appris sur les folds. Avec 95 courses, dont très peu de courses mouillées, un poids libre surapprend le fold qui contient la pluie.

Le mélange mesuré vaut 0,937. Le CatBoost seul vaut 0,927. Le meilleur modèle ne reçoit que 30 % du mélange. Les 20 % donnés au MLP et à la forêt, moins bien calibrés, éloignent les probabilités du modèle le plus juste. La diversité ne compense pas cette dilution sur cette validation.

On garde l'ensemble dans le compte rendu comme résultat négatif. La soumission utilise le CatBoost résiduel.

## Soumission

Une seule soumission, celle du CatBoost résiduel, sert de contrôle sur le classement public. Il n'y a pas de classement privé : le classement ne sert pas à choisir le modèle. Le choix reste le log loss de validation croisée.

Le fichier `submissions/res_catboost_2026-12-17.csv` (1 740 lignes) a été envoyé le 17 décembre 2026. Le score public est **1,221**, contre 0,927 en validation croisée. La validation est donc optimiste : les courses de test ne se comportent pas comme les folds. On ne règle pas le modèle sur ce chiffre. Il reste un contrôle, pas une cible.

Les graphes de confusion et de calibration sont dans `results/`.
