# Pricing, couverture et structuration de l'autocallable Phoenix

> **English summary.** A personal project on the Phoenix autocallable, the most common equity structured product, following
> the steps of a trading desk: pricing (Black-Scholes, Monte Carlo, Heston with calibration), discrete delta hedging with
> transaction costs, Deep Hedging with a CVaR objective (PyTorch), and product structuring for two client profiles with a
> genetic algorithm. Code and report are in French.

Projet personnel sur un seul produit, l'**autocallable Phoenix**, étudié dans l'ordre des étapes d'un *desk* qui le vend :
le pricer, le couvrir, puis le structurer pour un client.

**Question directrice : comment construire un Phoenix adapté à la demande d'un client ?**

Le rapport complet (63 pages) est dans [`Rapport/Rapport.pdf`](Rapport/Rapport.pdf). Les notebooks en suivent le plan et
produisent tous ses chiffres et toutes ses figures, avec une graine fixée.

## Plan

| Partie | Notebook | Contenu |
|---|---|---|
| 0 | [`Phase_0.ipynb`](Phase_0.ipynb) | Le Phoenix : mécanique, *cash-flows*, valeur actuelle |
| 1 | [`Phase_1.ipynb`](Phase_1.ipynb) | Black-Scholes, Monte Carlo, volatilité implicite, coupon d'équilibre |
| 2 | [`Phase_2.ipynb`](Phase_2.ipynb) | Modèle de Heston : fonction caractéristique, calibration (CMA-ES + moindres carrés), schéma QE |
| 3 | [`Phase_3.ipynb`](Phase_3.ipynb) | Couverture delta discrète sous Heston : erreur de couverture, coûts de transaction, marge |
| 4 | [`Phase_4.ipynb`](Phase_4.ipynb) | *Deep Hedging* : réseau de neurones qui minimise la CVaR de la banque |
| 5 | [`Phase_5.ipynb`](Phase_5.ipynb) | Structuration pour deux clients : algorithme génétique, vérification par *deep hedging* |

Le fil de chaque partie : une méthode classique, sa limite, un outil plus avancé qui y répond, puis un regard critique sur
cet outil.

## Ce que montre le projet

- Avec une seule volatilité, le coupon d'équilibre dépend d'un paramètre que le marché ne donne pas. Le modèle de Heston,
  calibré sur le *smile*, change nettement le coupon, car c'est le *skew* qui fixe le prix du *put* vendu par le client.
- La couverture delta à dates fixes laisse un risque irréductible (discrétisation, erreur de modèle, marché incomplet), et
  sa queue de pertes est plus lourde que sans couverture.
- Le *deep hedging*, avec la même information et le même instrument que le delta, divise par trois la CVaR de la banque au
  même coupon net, mais ne réduit ni l'écart-type ni le coupon.
- En structuration, une demande mal posée mène à un produit absurde : il faut traduire le besoin du client en contraintes,
  pas seulement maximiser le coupon.

## Organisation

```
Fonctions.py          toutes les fonctions du projet, une section par partie
Phase_0.ipynb ... Phase_5.ipynb
reseaux_phase4/       réseaux entraînés de la partie 4 (rechargés par défaut)
resultats_phase5/     table de l'étage 1 et réseaux de la partie 5 (rechargés par défaut)
Rapport/              Rapport.pdf
requirements.txt
```

## Lancer les notebooks

Python 3.12 :

```
pip install -r requirements.txt
jupyter lab
```

- Lancer les notebooks **depuis la racine du dépôt** : ils importent `Fonctions.py` et lisent `reseaux_phase4/` et
  `resultats_phase5/` par des chemins relatifs. La partie 5 recharge un réseau de la partie 4.
- Par défaut, les calculs longs ne sont pas refaits : `REENTRAINER = False` (partie 4) et `RECALCULER = False` (partie 5)
  rechargent les résultats sauvegardés. Réentraîner tous les réseaux de la partie 4 prend environ 1 h 20 sur CPU ;
  `RAPIDE = True` lance une version réduite en quelques minutes.

## Méthode de travail

J'ai mené ce projet avec Claude Code dans le rôle de tuteur : pour chaque partie, théorie, quiz de vérification, méthodes
numériques, notebook, puis analyse des résultats. Claude a écrit le code ; de mon côté, j'ai revu le plan et le fil directeur
à chaque étape, restreint l'étude, choisi les méthodes et remis en cause chaque décision. Le détail est dans la section
« Apprentissage » du rapport.

## Auteur

Enzo Lahaye — élève ingénieur.
