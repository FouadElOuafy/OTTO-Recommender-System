<div align="center">

# 🛒 OTTO : Multi-Objective Recommender System

**Prédire, pour chaque session d'achat en ligne, les produits qui seront cliqués, ajoutés au panier et achetés.**

![Python](https://img.shields.io/badge/Python-3.x-blue)
![DuckDB](https://img.shields.io/badge/DuckDB-Parquet-yellow)
![Plateforme](https://img.shields.io/badge/Plateforme-Kaggle%20CPU-20BEFF)
![Métrique](https://img.shields.io/badge/Métrique-Recall%4020%20pondéré-orange)
![Score](https://img.shields.io/badge/Score%20officiel-0.55401-brightgreen)

</div>

---

## 📌 1. Le projet en bref

OTTO est la plus grande boutique en ligne d'Allemagne. Quand un client navigue, le site doit lui proposer les produits qu'il va le plus probablement **cliquer**, **mettre au panier** ou **acheter**.
Le challenge Kaggle [OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system) nous donne le début de chaque session (la liste des produits vus, avec l'heure et le type d'action). Nous devons prédire **ce qui se passe après**.

Pour chaque session, il faut proposer **20 produits** pour chacune des 3 actions :

| Action | Ce qu'on prédit | Poids dans le score |
|---|---|---|
| `clicks` | le prochain produit cliqué (1 seule bonne réponse) | **10 %** |
| `carts` | tous les produits ajoutés au panier ensuite | **30 %** |
| `orders` | tous les produits achetés ensuite | **60 %** |

**Métrique : Recall@20 pondéré.**

```
score = 0,10 × R_clics + 0,30 × R_paniers + 0,60 × R_achats
```

Le Recall@20 mesure la part des bonnes réponses qui se trouvent dans nos 20 propositions. Comme les achats pèsent 60 %, c'est l'action la plus importante.

---

## 🗂️ 2. Les données

| Fichier | Contenu |
|---|---|
| `train.jsonl` (≈ 11 Go) | Sessions complètes sur 4 semaines : 12,9 millions de sessions |
| `test.jsonl` | 1 671 803 sessions tronquées : à nous de prédire la suite |
| `sample_submission.csv` | Format attendu : `session_type,labels` (5 015 409 lignes) |

Chaque événement contient : `aid` (identifiant du produit), `ts` (horodatage) et `type` (clic, panier ou achat).

---

## 🧠 3. Notre méthode

```mermaid
flowchart LR
    A[JSONL brut 11 Go] --> B[DuckDB : conversion en Parquet]
    B --> C[Validation chronologique : dernière semaine]
    B --> D[Matrices de co-visitation]
    D --> E[Candidats pondérés : récence + type d'action]
    E --> F[Top 20 produits par session et par action]
    F --> G[submission.csv]
```

### Étape 1 : conversion avec DuckDB
Le fichier JSONL est trop gros pour Pandas. **DuckDB** le lit directement et l'écrit en **Parquet** (compact et rapide). Les types d'action sont codés en nombres (0 = clic, 1 = panier, 2 = achat) et le temps en secondes.

### Étape 2 : validation chronologique
Pour éviter la **fuite de données**, la validation utilise les sessions de la **dernière semaine** du train. Chaque session est coupée à un point aléatoire : le début sert d'entrée, la suite sert de vérité. Les matrices de co-visitation de validation sont construites **uniquement avec les données antérieures** à cette semaine.

### Étape 3 : co-visitation
Idée simple : *« les clients qui ont vu le produit A ont aussi vu le produit B »*.
Pour chaque produit A, on compte les produits B vus dans la même session (à moins de 24 heures) et on garde les 30 meilleurs voisins. Nous construisons **deux matrices** :

| Matrice | Construite avec | Sert à prédire |
|---|---|---|
| `nb_all` | tous les événements, poids : clic 1, panier 6, achat 3 | les **clics** |
| `nb_buy` | uniquement paniers et achats | les **paniers** et **achats** |

Le calcul est découpé en **16 partitions** de sessions pour éviter le manque de mémoire, et on ne garde que les **15 derniers événements** de chaque session.

### Étape 4 : classement des candidats
Pour une session, on regarde ses derniers produits (jusqu'à 50). Chaque produit reçoit un poids :
- **plus récent = plus de poids** (décroissance de 0,95 par position),
- **panier = poids 4, achat = poids 2, clic = poids 1**.

On additionne ensuite les scores des voisins de chaque produit, plus un bonus pour les produits **déjà vus** dans la session (`self_w = 10`), car un client rachète ou remet souvent au panier un produit qu'il a déjà regardé. On garde les **20 meilleurs**.

---

## 🧪 4. Résultats

### Validation locale (100 000 sessions de la dernière semaine)

| Modèle | Clics | Paniers | Achats | **Score pondéré** |
|---|:--:|:--:|:--:|:--:|
| Baseline : historique inversé | 0,327 | 0,305 | 0,570 | 0,4661 |
| Co-visitation (réglage de base) | 0,482 | 0,366 | 0,541 | 0,4827 |
| **Co-visitation optimisée (50 %)** | 0,482 | 0,375 | 0,632 | **0,5400** |
| Co-visitation optimisée (100 %) | 0,498 | 0,386 | 0,624 | 0,5398 |

![Progression](results/progression_validation.png)
![Recall par type](results/recall_par_type.png)

### Réglage des paramètres
Cinq réglages testés. Le meilleur (D) regarde **50 événements** au lieu de 10, avec une décroissance lente et un poids plus fort pour les paniers. Le gain vient surtout des **achats**.

![Réglage](results/reglage.png)

### 🏆 Score officiel Kaggle

| Version | Données d'entraînement | Score public |
|---|---|:--:|
| V2 | 50 % du train | 0,54664 |
| **V3** | **100 % du train** | **0,55401** |

![Score officiel](results/score_officiel.png)

---

## 💡 5. Analyse et conclusions

1. **La co-visitation seule est déjà très forte.** Elle bat nettement la baseline sur les clics (+0,16) et les paniers (+0,07).
2. **Les achats dépendent de l'historique de la session.** Un client achète souvent un produit qu'il a déjà mis au panier ou regardé. Le premier modèle (historique court) perdait sur les achats ; allonger l'historique à 50 événements a fait passer le score de 0,483 à 0,540.
3. **Plus de données = meilleur score officiel** (+0,0074) même si la validation locale ne le montrait presque pas : les deux validations ne portent pas exactement sur les mêmes sessions, et seul le score officiel est fiable pour comparer 50 % et 100 %.
4. **La validation locale est cohérente avec le score officiel** (≈ 0,54 contre 0,547 à 50 %), ce qui confirme que notre protocole chronologique est correct.

### ⚠️ Limites
- **Aucun modèle d'apprentissage** n'a été entraîné (pas de LightGBM, pas de Word2Vec) : le classement est fait avec des règles de pondération réglées à la main.
- Les réglages ont été testés sur **un seul tirage** de 100 000 sessions de validation, sans répétition.
- La baseline (0,4661) provient d'un premier tirage de validation ; les tirages suivants diffèrent légèrement, donc la comparaison est approximative.
- La compétition est en **Late Submission** : le score n'est pas classé au leaderboard.

### 🔭 Pistes d'amélioration
- Ajouter un **ranking LightGBM** sur les candidats (un modèle par type d'action).
- Ajouter une **seconde génération de candidats** : Word2Vec + FAISS, popularité récente.
- Matrices de co-visitation **tenant compte de l'ordre** des produits.
- Évaluer la **couverture des candidats** (part des bonnes réponses présentes dans les candidats).

---

## 📁 6. Contenu du dépôt

```
OTTO-Recommender-System/
├── README.md              Ce fichier
├── notebook_otto.ipynb    Notebook Kaggle (code et sorties)
├── results/               Graphes et tableau de résultats
│   ├── progression_validation.png
│   ├── recall_par_type.png
│   ├── reglage.png
│   ├── score_officiel.png
│   └── resultats.csv
└── .gitignore             Exclut submission.csv et les données
```

Le fichier `submission.csv` (plusieurs centaines de Mo) et les données ne sont pas publiés.

---

## 🚀 7. Reproduire

1. Ouvrir un notebook **Kaggle** (CPU suffit), ajouter la compétition OTTO en entrée.
2. Exécuter les cellules du notebook dans l'ordre : vérifications, conversion Parquet, validation, co-visitation, prédiction.
3. Durée totale d'environ **30 à 45 minutes** sur 100 % des données (4 CPU, ≈ 34 Go de RAM).
4. Le fichier `/kaggle/working/submission.csv` est ensuite soumis à la compétition.

---

## 🙏 8. Références

- [Compétition OTTO sur Kaggle](https://www.kaggle.com/competitions/otto-recommender-system)
- DuckDB : moteur SQL analytique utilisé pour la préparation des données

---

<div align="center">

**Auteur : Fouad El Ouafy**

</div>
