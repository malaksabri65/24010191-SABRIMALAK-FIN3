# F8 : Battre la marche aléatoire — Prévision du signe du rendement quotidien du S&P 500 par régression logistique

Projet de science des données appliqué à la finance — **ENCG Settat** (Université Hassan 1er), cours BD & DS (Partie B), année universitaire 2026–2027.

| | |
|---|---|
| **Auteur** | Sabri Malak |
| **Code Apogée** | 24010191 |
| **Groupe et filière** | S7 FIN 3 |
| **Enseignant** | Mr Abderrahim Larhlimi |
| **Algorithme principal** | n° 8 — Régression logistique (comparaison facultative : n° 12 — Forêt aléatoire) |

## Problématique

> Un modèle de classification utilisant uniquement les rendements et la volatilité passés du S&P 500 prévoit-il le signe du rendement du jour suivant mieux que la référence naïve, sur une période de test postérieure à l'apprentissage ?

Si les rendements d'un indice boursier suivent une marche aléatoire, aucune règle fondée sur les cours passés ne peut battre le hasard (hypothèse d'efficience faible). Ce projet teste cette hypothèse avec un protocole strict, sans fuite temporelle.

**Objectif mesurable :** l'accuracy sur le jeu de test chronologique (20 % les plus récents) doit dépasser d'au moins **+2 points** la meilleure des deux références naïves, avec un test binomial unilatéral significatif au seuil de 5 % (p < 0,05).

## Jeu de données

- **Source :** série `SP500` (cours de clôture quotidiens du S&P 500), Federal Reserve Bank of St. Louis (FRED) — <https://fred.stlouisfed.org/series/SP500>
- **Licence :** données S&P Dow Jones Indices diffusées par FRED pour un usage pédagogique et académique (voir la page Notes de FRED).
- **Taille :** environ 2 500 observations quotidiennes (une dizaine d'années), jours ouvrés. Période exacte : *[à compléter : jj/mm/aaaa au jj/mm/aaaa]*.
- **Variable cible :** `y = 1` si le rendement logarithmique du lendemain est strictement positif, `0` sinon.
- **Limites :** un seul indice, période incluant le krach de mars 2020, prix nus (hors dividendes), pas de coûts de transaction.

### Variables

| Variable | Description | Rôle |
|---|---|---|
| `y` | 1 si $ret_{t+1} > 0$, sinon 0 | Cible |
| `prix` | Cours de clôture de l'indice (points) | Brute |
| `ret` | Rendement logarithmique : $ret_t = 100 \times \ln(P_t / P_{t-1})$ (en %) | Base |
| `ret_lag1` … `ret_lag5` | Rendements retardés de 1 à 5 jours | Explicative |
| `moy5`, `moy20` | Moyennes glissantes de `ret` sur 5 et 20 jours | Explicative |
| `vol5`, `vol20` | Écarts-types glissants de `ret` sur 5 et 20 jours | Explicative |

Au total, **10 variables explicatives numériques**, construites uniquement à partir du passé disponible à la clôture du jour $t$.

## Méthodologie

1. **Nettoyage :** suppression des jours fériés sans cotation (pas d'imputation), contrôle des doublons, conservation des valeurs atypiques (événements de marché réels), suppression des 20 premières lignes (fenêtres glissantes) et de la dernière (sans cible).
2. **Modèle :** régression logistique pénalisée (L1 ou L2), via `LogisticRegression` de scikit-learn.

   $$P(y=1 \mid x) = \sigma(z) = \frac{1}{1+e^{-z}}, \qquad z = \beta_0 + \beta^\top x$$

   La classe prédite est 1 si $p_i \ge s$, avec le seuil $s = 0{,}5$ (conservé tel quel, sans ajustement sur le test).
3. **Pipeline :** `StandardScaler` + `LogisticRegression`, ajustés sur l'apprentissage seulement (y compris dans chaque pli de validation croisée).
4. **Hyperparamètres testés :** `C` ∈ {0,001 ; 0,01 ; 0,1 ; 1 ; 10} et `penalty` ∈ {L1, L2}, par `GridSearchCV` avec `TimeSeriesSplit` à 5 plis.
5. **Prévention des fuites :** découpage chronologique strict **60 % / 20 % / 20 %** (apprentissage / validation / test), écart d'une observation entre les blocs, test utilisé une seule fois à la fin.
6. **Références naïves :** (a) classe majoritaire de l'apprentissage ; (b) signe de la veille.
7. **Métriques :** accuracy (principale), F1 et AUC (secondaires), test binomial unilatéral.
8. **Comparaison facultative :** forêt aléatoire (n° 12).

La graine aléatoire est fixée à `GRAINE = 42` pour garantir la reproductibilité.

## Résultats

> *[À compléter avec les valeurs de votre notebook]*

| Modèle | Accuracy validation | Accuracy test | F1 / AUC test |
|---|---|---|---|
| Référence (a) : classe majoritaire | [0,xxx ± 0,xxx] | [0,xxx] | [0,xxx] / 0,500 |
| Référence (b) : signe de la veille | [0,xxx ± 0,xxx] | [0,xxx] | [0,xxx] / [0,xxx] |
| **Régression logistique (n° 8)** | [0,xxx ± 0,xxx] | [0,xxx] | [0,xxx] / [0,xxx] |
| Forêt aléatoire (n° 12) | [0,xxx ± 0,xxx] | [0,xxx] | [0,xxx] / [0,xxx] |

- Meilleur réglage : `C = [...]`, pénalité `[...]`.
- Écart avec la meilleure référence naïve : [+x,xx] points (seuil requis : +2,0 points).
- Test binomial : p = [0,xxx] face à la référence, p = [0,xxx] face au hasard pur (50 %).
- Objectif : **[atteint / non atteint]**.

Un résultat proche de 50 % reste conforme à l'hypothèse d'efficience faible : un modèle linéaire simple sur données endogènes ne suffit pas à battre la marche aléatoire.

## Structure du dépôt

```
.
├── notebooks/
│   └── F08_25007743.ipynb     # notebook principal
├── figures/                   # figures générées (fig1_prix.png, fig2_distribution_autocorr.png,
│                              #   fig3_resultats_confusion.png, fig_variables.png, ...)
├── requirements.txt           # dépendances Python
└── README.md
```

> Vérifiez que le nom du notebook et des figures correspond bien à votre dépôt.

## Installation et exécution

```bash
# 1. Cloner le dépôt
git clone https://github.com/malaksabri65/24010191-SABRI-FIN3.git
cd 24010191-SABRI-FIN3

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Lancer Jupyter puis ouvrir le notebook
jupyter notebook notebooks/F08_25007743.ipynb
```

Dans Jupyter, utiliser **« Redémarrer et tout exécuter »** (Restart & Run All). Aucun GPU n'est nécessaire.

## Limites et pistes d'amélioration

- **Limites :** un seul indice, environ dix ans de données, un unique découpage de test, accuracy qui pèse toutes les séances de la même façon, absence de frais de transaction, léger risque de data snooping (16 configurations essayées au total).
- **Pistes :** (1) ajouter des variables exogènes (VIX, courbe des taux, spreads de crédit) ; (2) évaluer par validation glissante (walk-forward) avec une métrique financière nette de frais (ratio de Sharpe net).

## Déclaration d'usage des outils d'IA

- **Assistant d'IA (Claude, Anthropic), 17/11/2026 :** aide à la structuration du code du notebook, génération des commentaires à partir des sorties et rédaction explicative de la régression logistique. Code lu et exécuté intégralement, sorties vérifiées, commentaires relus et reformulés.
- **Support de cours `Tp_ML.ipynb` (2026) :** rappel des pipelines scikit-learn et des métriques, adapté au sujet F8.

## Références

1. Federal Reserve Bank of St. Louis (FRED), série S&P 500 (`SP500`), <https://fred.stlouisfed.org/series/SP500>.
2. E. F. Fama, « Efficient Capital Markets: A Review of Theory and Empirical Work », *The Journal of Finance*, vol. 25, n° 2, p. 383–417, 1970.
3. D. W. Hosmer, S. Lemeshow et R. X. Sturdivant, *Applied Logistic Regression*, 3e éd., Wiley, 2013.
4. C. Krauss, X. A. Do et N. Huck, « Deep neural networks, gradient-boosted trees, random forests: Statistical arbitrage on the S&P 500 », *European Journal of Operational Research*, vol. 259, n° 2, p. 689–702, 2017.
5. F. Pedregosa et al., « Scikit-learn: Machine Learning in Python », *Journal of Machine Learning Research*, vol. 12, p. 2825–2830, 2011.
6. Support du cours BD & DS, *Principaux algorithmes de Machine Learning* et notebook `Tp_ML.ipynb`, ENCG Settat, 2026.
