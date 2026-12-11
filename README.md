# Application d'analyse par Machine Learning : plan du projet et guide de l'équipe

> Une application Python qui permet à l'utilisateur d'**importer, explorer, nettoyer, modéliser, évaluer, visualiser et exporter** les résultats d'un jeu de données, avec les algorithmes classiques de Machine Learning.
> Ce README est à la fois le **plan Scrum** (5 semaines, équipe de 4) et le **manuel technique** (tous les concepts et outils nécessaires).

---

## Table des matières

1. [Présentation du projet](#1-présentation-du-projet)
2. [Hypothèses et questions à clarifier](#2-hypothèses-et-questions-à-clarifier)
3. [Technologies utilisées](#3-technologies-utilisées)
4. [Architecture](#4-architecture)
5. [Cadre Scrum pour notre équipe](#5-cadre-scrum-pour-notre-équipe)
6. [Product Backlog](#6-product-backlog)
7. [Planning des sprints (5 semaines)](#7-planning-des-sprints-5-semaines)
8. [Variante en 4 semaines](#8-variante-en-4-semaines)
9. [Connaissances techniques, glossaire et concepts](#9-connaissances-techniques-glossaire-et-concepts)
10. [Aide-mémoire des algorithmes](#10-aide-mémoire-des-algorithmes)
11. [Métriques de performance](#11-métriques-de-performance)
12. [Modèles de code réutilisables](#12-modèles-de-code-réutilisables)
13. [Workflow Git et règles de travail](#13-workflow-git-et-règles-de-travail)
14. [Jeux de données pour les tests](#14-jeux-de-données-pour-les-tests)
15. [Risques et solutions](#15-risques-et-solutions)
16. [Installation et utilisation](#16-installation-et-utilisation)
17. [Checklist des livrables finaux](#17-checklist-des-livrables-finaux)

---

## 1. Présentation du projet

### Objectif
Offrir aux étudiants une expérience pratique de la programmation et du machine learning en construisant une **application Python polyvalente** qui analyse un jeu de données qualitatives ou quantitatives.

### Algorithmes demandés
| Famille | Algorithmes |
|---|---|
| Modèles linéaires | Régression simple, polynomiale, multiple et logistique |
| Arbres | Arbre de décision, Random Forest |
| Probabiliste | Naïve Bayes |
| À marge | Machine à vecteurs de support (SVM) |
| Basés sur la distance | K plus proches voisins (KNN), K-Means |
| Deep learning | Réseaux de neurones artificiels (MLP) |

### Fonctionnalités principales demandées

| N° | Fonctionnalité | Ce que cela signifie concrètement |
|---|---|---|
| 1 | **Interface utilisateur intuitive** | Créer, importer ou récupérer un jeu de données depuis une plateforme |
| 2 | **Représentation des données** | Graphiques clairs et explicites du jeu de données |
| 3 | **Gestion des données** | Nettoyage, valeurs manquantes, normalisation |
| 4 | **Algorithmes de ML** | Tous les algorithmes ci-dessus, l'utilisateur choisit le meilleur |
| 5 | **Validation des modèles** | Métriques et validation croisée pour des résultats fiables |
| 6 | **Visualisation des résultats** | Graphiques et tableaux qui rendent les performances lisibles |
| 7 | **Export** | Résultats, modèles entraînés et graphiques |
| 8 | **Documentation et tutoriels** | Documentation du code, tutoriel utilisateur, explication de chaque algorithme |

---

## 2. Hypothèses et questions à clarifier

**Hypothèses de ce plan**
- Équipe de **4 étudiants**, environ **12 à 15 heures par semaine** chacun (soit 50 à 60 heures d'équipe par semaine).
- **5 sprints d'une semaine** (une variante en 4 semaines est décrite dans la [section 8](#8-variante-en-4-semaines)).
- Les algorithmes sont utilisés via **scikit-learn**.

**À demander à l'enseignante avant le Sprint 1**
1. « Implémenter les algorithmes » veut-il dire *utiliser une bibliothèque* ou *les coder from scratch* ?
   Si c'est from scratch : ajouter environ 40 % aux estimations, et commencer par la régression linéaire, KNN et K-Means (les plus faciles à coder à la main).
2. Existe-t-il une technologie d'interface imposée (Tkinter, PyQt, web) ?
3. Quels sont les livrables (code, rapport, démo, slides) et la date limite ?
4. Keras, TensorFlow ou PyTorch sont-ils autorisés pour le réseau de neurones, ou le MLP de scikit-learn suffit-il ?

---

## 3. Technologies utilisées

| Usage | Outil | Pourquoi |
|---|---|---|
| Langage | **Python 3.11** | Standard en ML |
| Interface | **Streamlit** | Le moyen le plus rapide de construire une application de données interactive, bien plus rapide que Tkinter ou PyQt |
| Données | **pandas, numpy** | Tableaux et matrices numériques |
| ML | **scikit-learn** | Tous les algorithmes requis avec une API cohérente |
| Graphiques | **matplotlib, seaborn, plotly** | Graphiques statiques et interactifs |
| Sauvegarde des modèles | **joblib** | Enregistrer et recharger les modèles entraînés |
| Entrées/sorties Excel | **openpyxl** | Lire et écrire des fichiers `.xlsx` |
| Tests | **pytest** | Tests unitaires |
| Qualité du code | **ruff ou flake8, black** | Analyse statique et formatage |
| Collaboration | **Git + GitHub**, GitHub Projects ou Trello | Code et tableau Scrum |

---

## 4. Architecture

```
PFM_python/
├── app.py                      # Point d'entrée Streamlit : menu des pages (avec icônes) et accueil
├── .streamlit/config.toml      # thème de couleurs
├── pages/
│   ├── 1_Data.py               # importer / créer / récupérer un jeu de données
│   ├── 2_Explore.py            # graphiques et statistiques
│   ├── 3_Preprocess.py         # nettoyage, encodage, normalisation, découpage train/test
│   ├── 4_Model.py              # choix de l'algorithme et des hyperparamètres, entraînement
│   ├── 5_Results.py            # métriques et graphiques de résultats
│   ├── 6_Export.py             # export des données, résultats, modèle et rapports
│   └── 7_Help.py               # tutoriels et explications des algorithmes
├── components/                 # sections réutilisables des pages
│   ├── preprocess_section.py   # valeurs aberrantes et encodage (page Preprocess)
│   ├── clustering_section.py   # K-Means (pages Model et Results)
│   ├── classification_section.py   # matrice de confusion, ROC, frontière de décision (page Results)
│   ├── comparison_section.py   # comparaison des modèles entraînés (page Results)
│   └── prediction_section.py   # prédiction sur de nouvelles données (page Predict)
├── core/                       # TOUTE la logique est ici (aucun code d'interface, sauf ui.py)
│   ├── data_loader.py          # CSV / Excel / JSON / OpenML / URL / jeux d'exemple
│   ├── importer.py             # import de jeux de données
│   ├── preprocessing.py        # valeurs manquantes, encodage, normalisation, outliers, découpage
│   ├── clustering.py           # K-Means et métriques de clustering
│   ├── models.py               # fabrique de modèles : nom -> pipeline scikit-learn
│   ├── model_plots.py          # graphiques propres à l'algorithme (arbre, importance, courbe de perte)
│   ├── model_io.py             # export et import d'un modèle entraîné
│   ├── evaluation.py           # métriques, validation croisée, comparaison
│   ├── visualization.py        # graphiques d'exploration, de régression et de clusters
│   ├── classification_plots.py # heatmap de confusion, courbe ROC, frontière de décision
│   ├── export.py               # graphiques PNG, rapports HTML et PDF
│   ├── results_export.py       # fichiers de la page Export : CSV, Excel, modèle, rapports
│   ├── manual.py               # création d'un jeu de données à la main (tableau éditable)
│   ├── state.py                # définition centrale des clés de st.session_state
│   └── ui.py                   # thème commun : palette, icônes, en-tête de page, suivi de progression, navigation
├── docs/                       # tutorial.md (tutoriel), algorithms/ (explications des algorithmes)
├── tests/                      # tests unitaires pytest pour core/
├── data/sample/                # petits jeux de données pour les démos et les tests
├── pytest.ini
├── requirements.txt
└── README.md
```

### Deux règles de conception
1. **L'interface ne contient jamais de logique ML.** `pages/` appelle seulement `core/`. Le code est ainsi testable, et quatre personnes peuvent travailler en parallèle sans conflits de fusion.
2. **Le type de tâche est détecté automatiquement.** Une fois la colonne cible choisie, l'application n'affiche que les algorithmes compatibles :

| Colonne cible | Tâche | Algorithmes proposés |
|---|---|---|
| Nombre continu | **Régression** | Linéaire (simple/multiple/polynomiale), Arbre, Forêt, SVR, KNN, MLP |
| Catégorielle ou peu de valeurs distinctes | **Classification** | Logistique, Arbre, Forêt, Naïve Bayes, SVM, KNN, MLP |
| Aucune sélectionnée | **Clustering** | K-Means |

### Flux de données

```
Import des données -> Exploration -> Prétraitement -> Découpage train/test -> Choix du modèle -> Entraînement
                                                                                                    |
                          Export  <-  Visualisation des résultats  <-  Évaluation  <---------------+
```

---

## 5. Cadre Scrum pour notre équipe

### 5.1 Vocabulaire

| Terme | Signification pour vous |
|---|---|
| **Product Backlog** | Liste ordonnée de tout ce que l'application doit faire |
| **User Story** | « En tant que *[utilisateur]*, je veux *[fonctionnalité]* afin de *[bénéfice]* » |
| **Story Points** | Estimation relative de l'effort (suite de Fibonacci : 1, 2, 3, 5, 8). Pas des heures |
| **Sprint** | Itération fixe d'une semaine qui se termine par un incrément fonctionnel |
| **Sprint Backlog** | Stories choisies pour le sprint en cours, découpées en tâches |
| **Vélocité** | Points réellement terminés pendant un sprint, utilisés pour prévoir les suivants |
| **Incrément** | L'application fonctionnelle et démontrable à la fin d'un sprint |
| **Definition of Ready (DoR)** | Une story n'entre dans un sprint que si elle a des critères d'acceptation, une estimation et aucune dépendance bloquante |
| **Definition of Done (DoD)** | Liste de contrôle qu'une story doit satisfaire pour être considérée comme terminée |
| **Burndown chart** | Points restants représentés en fonction du temps |
| **MoSCoW** | Étiquettes de priorité : **M**ust, **S**hould, **C**ould, **W**on't |
| **Walking skeleton** | Une version très fine de bout en bout (import -> traitement -> modèle -> résultat), construite en premier puis enrichie |
| **Epic** | Un groupe de stories liées (ex. « Prétraitement ») |
| **Spike** | Une courte investigation limitée dans le temps (ex. « peut-on appeler l'API Kaggle ? ») |
| **Dette technique** | Raccourcis qui coûteront du temps plus tard |

### 5.2 Rôles (les 4 membres codent toujours)

| Rôle | Responsabilité |
|---|---|
| **Product Owner (PO)** | Gère les priorités et les critères d'acceptation ; parle au nom de l'enseignante et des utilisateurs |
| **Scrum Master (SM)** | Anime les cérémonies, lève les blocages, protège le processus |
| **Développeurs** | Les quatre membres (le PO et le SM développent aussi) |

**Faites tourner les rôles de PO et de SM à chaque sprint** pour que chacun vive les deux rôles. À 4, le PO et le SM sont deux personnes différentes à chaque sprint, et les deux autres sont développeurs à plein temps pendant ce sprint. Au Sprint 4, tout le monde aura tenu un rôle.

### 5.3 Cérémonies

| Cérémonie | Quand | Durée | Résultat |
|---|---|---|---|
| **Sprint Planning** | Jour 1 | 1 h | Objectif du sprint et sprint backlog |
| **Daily Scrum** | Chaque jour (asynchrone sur le chat possible) | 15 min | « Hier / aujourd'hui / blocages » |
| **Backlog Refinement** | Milieu de sprint | 30 min | Prochaines stories clarifiées et estimées |
| **Sprint Review** | Dernier jour | 30 min | Démo en direct de l'incrément |
| **Rétrospective** | Dernier jour | 30 min | Actions *Garder / Arrêter / Essayer* |

### 5.4 Definition of Done (à copier dans votre tableau)

- [ ] Le code fonctionne et ne plante pas sur les jeux de données d'exemple
- [ ] Fusionné via une **pull request relue par un autre membre**
- [ ] La logique de `core/` a au moins un **test unitaire**
- [ ] Les fonctions et classes ont des **docstrings**
- [ ] Une courte explication de la fonctionnalité est ajoutée à `docs/` ou au tutoriel
- [ ] La story a été **démontrée** lors de la Sprint Review

### 5.5 Spécialisation proposée (tout le monde aide partout)

| Membre | Rôle | Spécialité |
|---|---|---|
| **Asmae Akdi (Dev A)** | Données et prétraitement | Ingestion, nettoyage, encodage, normalisation, import depuis des plateformes |
| **Adam Chaara (Dev B)** | Modélisation | Framework de modèles, algorithmes, hyperparamètres, réseau de neurones |
| **Yousra Saouiki (Dev C)** | Évaluation et visualisation | Métriques, validation croisée, graphiques d'exploration, graphiques de résultats, comparaison |
| **Hajar Tigharmte (Dev D)** | Interface, export, documentation et QA | Navigation et UX, export, tests unitaires, README, tutoriels, démo finale |

**Faites de la programmation en binôme** sur les stories les plus difficiles : le framework de modèles, le réseau de neurones et l'export du rapport. À 4, on peut aussi former **deux binômes** sur les plus grosses stories, ou désigner chaque sprint une personne dédiée à la relecture du code.

### 5.6 Tableau d'équipe

Colonnes : `Backlog` -> `Sprint Backlog` -> `In Progress` -> `Review` -> `Done`.
Gardez un **burndown chart par sprint** ; avec les notes de revue et les actions de rétrospective, c'est un excellent matériau pour votre rapport final.

---

## 6. Product Backlog

**Total : environ 150 points.** Les stories **Must** seules (environ 105 points) satisfont déjà tous les éléments du descriptif du projet.

| Epic | ID | Story | Pts | MoSCoW |
|---|---|---|---|---|
| **E1 Ingestion** | US1 | Importer un CSV / Excel / JSON | 3 | M |
| | US2 | Charger des jeux de données d'exemple (sklearn / OpenML) | 2 | M |
| | US3 | Récupérer depuis une plateforme (API Kaggle / OpenML / URL) | 5 | S |
| | US4 | Créer un jeu de données à la main (tableau éditable) | 3 | S |
| **E2 Exploration** | US5 | Aperçu : dimensions, types, `describe`, % de valeurs manquantes | 3 | M |
| | US6 | Graphiques univariés : histogramme, boxplot, diagramme en barres | 3 | M |
| | US7 | Bivarié / multivarié : nuage de points, heatmap de corrélation, pairplot | 5 | M |
| **E3 Prétraitement** | US8 | Valeurs manquantes (suppression / moyenne / médiane / mode) | 3 | M |
| | US9 | Doublons et outliers (IQR, z-score) | 3 | S |
| | US10 | Encodage des variables catégorielles (one-hot, ordinal) | 3 | M |
| | US11 | Normalisation (standard, min-max) | 2 | M |
| | US12 | Choix de la cible et des features, découpage train/test | 3 | M |
| | US13 | Historique des étapes, annulation et réinitialisation | 3 | S |
| **E4 Algorithmes** | US14 | Framework de modèles (fabrique + formulaire d'hyperparamètres dynamique) | 5 | M |
| | US15 | Régression linéaire : simple, multiple, polynomiale | 5 | M |
| | US16 | Régression logistique | 3 | M |
| | US17 | K plus proches voisins (KNN) | 2 | M |
| | US18 | Arbre de décision (+ graphique de l'arbre) | 3 | M |
| | US19 | Naïve Bayes | 2 | M |
| | US20 | SVM (noyaux linéaire, RBF, polynomial) | 3 | M |
| | US21 | Random Forest (+ importance des features) | 3 | M |
| | US22 | K-Means (+ méthode du coude) | 3 | M |
| | US23 | Réseau de neurones (MLP) | 5 | M |
| **E5 Validation** | US24 | Métriques de régression (MAE, MSE, RMSE, R²) | 2 | M |
| | US25 | Métriques de classification + matrice de confusion | 3 | M |
| | US26 | Validation croisée (k-fold) | 3 | M |
| | US27 | Métriques de clustering (silhouette, inertie) | 2 | M |
| | US28 | Tableau de comparaison des modèles | 3 | S |
| | US29 | Réglage des hyperparamètres (GridSearchCV) | 5 | C |
| **E6 Visualisation** | US30 | Graphiques de régression : droite ajustée, résidus, prédit vs réel | 3 | M |
| | US31 | Graphiques de classification : heatmap de confusion, ROC, frontière de décision 2D | 5 | S |
| | US32 | Graphique des clusters (PCA en 2D) | 3 | M |
| | US33 | Courbe d'apprentissage / courbe de perte du réseau de neurones | 3 | C |
| **E7 Export** | US34 | Exporter les résultats en CSV / Excel | 2 | M |
| | US35 | Exporter et importer un modèle entraîné (joblib) | 3 | M |
| | US36 | Exporter les graphiques (PNG) + rapport PDF/HTML | 5 | S |
| | US37 | Prédire sur de nouvelles données | 3 | S |
| **E8 Documentation** | US38 | README, guide d'installation, docstrings | 3 | M |
| | US39 | Pages d'explication des algorithmes dans l'application | 5 | M |
| | US40 | Tutoriel utilisateur (étapes + captures d'écran ou vidéo) | 5 | M |
| **E9 Technique** | T1 | Dépôt, environnement virtuel, branches, lint | 3 | M |
| | T2 | Squelette de l'interface et navigation | 3 | M |
| | T3 | Tests unitaires pour `core/` | 5 | S |
| | T4 | Gestion des erreurs et finitions UX | 3 | M |
| | T5 | Démo finale, rapport, slides | 3 | M |

### Exemple de story bien rédigée (utilisez ce format)

> **US8 : Valeurs manquantes**
> *En tant qu'utilisateur, je veux choisir comment les valeurs manquantes sont traitées pour chaque colonne, afin que mon modèle puisse s'entraîner sans erreur.*
>
> **Critères d'acceptation**
> - L'interface liste les colonnes qui ont des valeurs manquantes et leur pourcentage.
> - Je peux choisir suppression des lignes / moyenne / médiane / mode pour chaque colonne.
> - Après application, l'aperçu affiche 0 valeur manquante pour cette colonne.
> - La moyenne et la médiane ne sont proposées que pour les colonnes numériques.

---

## 7. Planning des sprints (5 semaines)

| Sprint | Semaine | Thème | Points |
|---|---|---|---|
| 1 | Semaine 1 | Fondations et walking skeleton | 29 |
| 2 | Semaine 2 | Gestion des données et exploration | 30 |
| 3 | Semaine 3 | Algorithmes de base et validation | 30 |
| 4 | Semaine 4 | Réseau de neurones, comparaison, export (**gel des fonctionnalités**) | 30 |
| 5 | Semaine 5 | Finitions, documentation, livraison | 31 |

### Sprint 1 (Semaine 1) : Fondations et walking skeleton
**Objectif :** importer un CSV, voir un aperçu, entraîner un modèle, voir une métrique.
**Stories :** T1, T2, US1, US2, US5, US12, US14, US15, US24

| Dev | Travail |
|---|---|
| **A** | Chargeurs US1 et US2, aperçu US5 |
| **B** | Fabrique de modèles US14, régression linéaire US15 (simple, multiple, polynomiale avec `PolynomialFeatures`) |
| **C** | Métriques de régression US24, choix cible/features et découpage US12 |
| **D** | T1 dépôt, lint, règles Git, tableau ; T2 squelette de l'interface et navigation |

- **Tout le monde apprend aussi :** le flux Git, les bases de pandas, l'API `fit` / `predict` de scikit-learn.
- **Démo :** parcours complet sur le jeu de données California Housing.
- **Contrôle de vélocité :** comparer les points terminés avec 29. Si l'écart dépasse 20 %, replanifier les sprints suivants. À 4, vous pouvez largement dépasser 29 : dans ce cas, avancez des stories **Should** des sprints suivants.

### Sprint 2 (Semaine 2) : Gestion des données et exploration
**Objectif :** un utilisateur peut nettoyer et visualiser n'importe quel jeu de données.
**Stories :** US4, US6, US7, US8, US9, US10, US11, US13, US16, US17

| Dev | Travail |
|---|---|
| **A** | US8, US9, US10, US11 : valeurs manquantes, outliers, encodage, normalisation |
| **B** | US16 régression logistique, US17 KNN ; brancher la sortie du prétraitement sur les modèles |
| **C** | Graphiques d'exploration US6 et US7 |
| **D** | US13 historique des étapes avec annulation, US4 jeu de données manuel, gestion de l'état dans `core/state.py` |

- **Démo :** jeu de données Titanic : nettoyer, encoder, normaliser, puis classer avec la régression logistique et KNN.
- **Risque principal :** la gestion de l'état dans Streamlit. Tout garder dans `st.session_state`, avec les clés documentées dans `core/state.py`.

### Sprint 3 (Semaine 3) : Algorithmes de base et validation
**Objectif :** tous les algorithmes supervisés classiques plus K-Means, avec leurs métriques.
**Stories :** US18, US19, US20, US21, US22, US25, US26, US27, US30, US31

| Dev | Travail |
|---|---|
| **A** | US22 K-Means, US27 métriques de clustering, US19 Naïve Bayes, détection automatique du type de tâche |
| **B** | US18 arbre de décision, US20 SVM, US21 Random Forest |
| **C** | US25 métriques de classification, US26 validation croisée, US30 graphiques de régression |
| **D** | US31 graphiques de classification (heatmap de confusion, ROC, frontière de décision) ; début des tests unitaires de `core/` |

- **Démo :** jeux de données Iris et Breast Cancer avec chaque algorithme, tableaux de métriques et graphiques.

### Sprint 4 (Semaine 4) : Réseau de neurones, comparaison, export
**Objectif :** une application complète sur le plan des fonctionnalités.
**Stories :** US23, US28, US32, US33, US34, US35, US37, T3, US38

| Dev | Travail |
|---|---|
| **A** | US37 prédiction sur de nouvelles données, US35 export/import de modèle |
| **B** | US23 MLP, US33 courbe de perte |
| **C** | US28 tableau de comparaison, US32 graphique des clusters |
| **D** | US34 export des résultats, T3 tests unitaires, US38 README |

- **Démo :** comparer 5 modèles ou plus sur un même jeu de données, exporter le meilleur, le recharger et prédire.
- **Règle stricte :** **gel des fonctionnalités** à la fin de ce sprint. Ensuite, uniquement des corrections de bugs, de la documentation et des finitions.

### Sprint 5 (Semaine 5) : Finitions, documentation, livraison
**Objectif :** un produit présentable et documenté.
**Stories :** US36, US39, US40, US3, US29, T4, T5

| Dev | Travail |
|---|---|
| **A** | US3 import depuis une plateforme, T4 gestion des erreurs pour les données et le prétraitement |
| **B** | US29 GridSearch, relecture de toutes les explications d'algorithmes |
| **C** | US36 export du rapport (PDF/HTML), T4 gestion des erreurs pour les modèles et les résultats |
| **D** | US40 tutoriel, T5 rapport final et slides, finitions UX |
| **Tous** | US39 (chacun documente les algorithmes qu'il a implémentés), chasse aux bugs, répétition de la démo finale |

- **À abandonner en premier en cas de manque de temps :** US3 et US29.
- **Remarque :** à 4, le plan en 5 semaines offre une marge. Utilisez-la pour les tests et la documentation plutôt que pour ajouter des fonctionnalités.


---

## 8. Variante en 4 semaines

Avec une équipe de 4, cette variante est réaliste. La capacité supplémentaire (environ 35 à 40 points par sprint) absorbe les sprints fusionnés.

- Supprimer tous les éléments **Could** (US29, US33) et les stories **Should** US3, US4, US36 (environ 25 points économisés).
- **Fusionner les Sprints 4 et 5.** Garder les stories du Sprint 4, et faire la documentation (US38 à US40), T4 et T5 en continu dès le Sprint 2.
- Commencer le brouillon du tutoriel au Sprint 3.

---

## 9. Connaissances techniques, glossaire et concepts

### 9.1 Vocabulaire de base du machine learning

| Terme | Explication |
|---|---|
| **Apprentissage supervisé** | Apprendre à partir d'exemples étiquetés. Se divise en **régression** (prédire un nombre) et **classification** (prédire une classe) |
| **Apprentissage non supervisé** | Pas d'étiquettes ; l'algorithme trouve une structure (ex. **clustering** avec K-Means) |
| **Feature (X)** | Une colonne d'entrée |
| **Cible (y)** | La colonne à prédire |
| **Découpage train/test** | Généralement 80/20. On entraîne sur le train et on évalue sur des données **jamais vues** |
| **Surapprentissage (overfitting)** | Le modèle mémorise les données d'entraînement et se comporte mal sur de nouvelles données |
| **Sous-apprentissage (underfitting)** | Le modèle est trop simple pour capter la tendance |
| **Compromis biais-variance** | Les modèles simples ont un biais élevé ; les modèles complexes ont une variance élevée |
| **Hyperparamètre** | Un réglage choisi *avant* l'entraînement (ex. `k` dans KNN) |
| **Paramètre** | Une valeur *apprise* pendant l'entraînement (ex. les coefficients d'une régression) |
| **Validation croisée (k-fold)** | Découper les données en k parties, entraîner k fois en testant à chaque fois sur une partie différente, puis faire la moyenne. Plus fiable qu'un seul découpage |
| **Fuite de données (data leakage)** | Des informations du jeu de test qui passent dans l'entraînement (ex. ajuster un scaler sur tout le jeu de données avant le découpage). **Toujours ajuster scalers et encodeurs sur le train uniquement**, puis transformer le test |
| **Pipeline** | Enchaîne prétraitement et modèle pour que les étapes soient appliquées de façon cohérente |
| **Classes déséquilibrées** | Une classe est beaucoup plus rare. L'accuracy devient trompeuse ; utiliser F1 ou le rappel |
| **Régularisation** | Une pénalité qui décourage les modèles trop complexes (paramètre `C` ou `alpha`) |
| **Importance des features** | Un score de la contribution de chaque feature aux prédictions d'un modèle |
| **Époque / itération** | Un passage sur les données d'entraînement (réseaux de neurones) |
| **Fonction de perte (loss)** | La quantité qu'un modèle cherche à minimiser pendant l'entraînement |
| **Taux d'apprentissage (learning rate)** | Taille de chaque pas de mise à jour pendant l'entraînement |

### 9.2 Préparation des données

| Sujet | Explication |
|---|---|
| **Imputation** | Remplir les valeurs manquantes : moyenne ou médiane pour les nombres, mode pour les catégories |
| **Outliers** | Valeurs extrêmes. **Règle IQR :** une valeur est un outlier si elle est inférieure à Q1 − 1,5·IQR ou supérieure à Q3 + 1,5·IQR. **Règle du z-score :** \|z\| > 3 |
| **Standardisation** | (x − moyenne) / écart-type. Résultat : moyenne 0, écart-type 1 |
| **Normalisation (min-max)** | Remettre à l'échelle dans [0, 1] |
| **Encodage one-hot** | Une colonne binaire par catégorie. Attention aux colonnes qui ont beaucoup de valeurs distinctes |
| **Encodage ordinal / label** | Des entiers pour des catégories *ordonnées* (ex. faible < moyen < élevé) |
| **Multicolinéarité** | Features fortement corrélées ; gêne l'interprétation des régressions linéaire et logistique |
| **Données qualitatives** | Catégories (couleur, pays). Doivent être encodées |
| **Données quantitatives** | Nombres (âge, prix). Continues ou discrètes |

### 9.3 Quels algorithmes ont besoin de normalisation ?

| Ont besoin de normalisation | N'ont pas besoin de normalisation |
|---|---|
| KNN, SVM, K-Means, MLP, régression logistique | Arbre de décision, Random Forest, Naïve Bayes (gaussien) |

---

## 10. Aide-mémoire des algorithmes

| Algorithme | Tâche | Classe scikit-learn | Hyperparamètres clés | Remarques et pièges |
|---|---|---|---|---|
| Régression linéaire simple / multiple | Régression | `LinearRegression` | aucun | « Simple » signifie une seule feature. Sensible aux outliers |
| Régression polynomiale | Régression | `PolynomialFeatures` + `LinearRegression` | `degree` | Un degré élevé provoque du surapprentissage |
| Régression logistique | **Classification** (malgré son nom) | `LogisticRegression` | `C`, `penalty` | Nécessite la normalisation, donne des probabilités |
| Arbre de décision | Les deux | `DecisionTreeClassifier` / `Regressor` | `max_depth`, `min_samples_split` | Surapprend facilement ; lisible ; pas de normalisation nécessaire |
| Random Forest | Les deux | `RandomForestClassifier` / `Regressor` | `n_estimators`, `max_depth` | Beaucoup d'arbres moyennés ; donne l'importance des features |
| Naïve Bayes | Classification | `GaussianNB` (continu), `MultinomialNB` (comptages) | `var_smoothing`, `alpha` | Suppose les features indépendantes. `MultinomialNB` refuse les valeurs négatives : ne pas standardiser pour lui |
| SVM | Les deux | `SVC`, `SVR` | `kernel`, `C`, `gamma` | Nécessite la normalisation ; lent sur de gros jeux de données |
| KNN | Les deux | `KNeighborsClassifier` / `Regressor` | `n_neighbors`, `metric` | Nécessite la normalisation ; lent à la prédiction |
| K-Means | Clustering | `KMeans` | `n_clusters`, `n_init` | Nécessite la normalisation. Choisir k avec la méthode du coude ou la silhouette |
| Réseau de neurones (MLP) | Les deux | `MLPClassifier` / `MLPRegressor` | `hidden_layer_sizes`, `activation`, `learning_rate_init`, `max_iter` | Nécessite la normalisation. Commencer par le MLP de scikit-learn ; Keras est optionnel |

### Comment fonctionne chaque algorithme (une phrase par algorithme pour les pages d'aide de l'application)

- **Régression linéaire :** ajuste la droite (ou l'hyperplan) qui minimise les erreurs au carré.
- **Régression polynomiale :** ajoute des puissances des features (x², x³...) puis ajuste un modèle linéaire, ce qui permet d'apprendre des courbes.
- **Régression logistique :** applique une sigmoïde à un score linéaire pour donner une probabilité entre 0 et 1.
- **Arbre de décision :** pose une suite de questions oui/non sur les features pour découper les données en groupes purs.
- **Random Forest :** entraîne beaucoup d'arbres sur des sous-ensembles aléatoires de données et de features, puis vote ou fait la moyenne.
- **Naïve Bayes :** utilise le théorème de Bayes avec l'hypothèse « naïve » que les features sont indépendantes.
- **SVM :** cherche la frontière avec la **plus grande marge** entre les classes ; les noyaux permettent de tracer des frontières courbes.
- **KNN :** prédit à partir des k points d'entraînement les plus proches.
- **K-Means :** affecte les points au centroïde le plus proche puis recalcule les centroïdes, en boucle.
- **MLP :** couches de neurones connectés, entraînées par **rétropropagation** et descente de gradient.

---

## 11. Métriques de performance

### Régression
| Métrique | Signification |
|---|---|
| **MAE** | Erreur absolue moyenne, facile à lire, dans la même unité que la cible |
| **MSE / RMSE** | Erreur quadratique et sa racine ; pénalise davantage les grosses erreurs |
| **R²** | Part de la variance expliquée. 1 est parfait, 0 ne fait pas mieux que prédire la moyenne |

### Classification
| Métrique | Signification |
|---|---|
| **Accuracy** | Part de prédictions correctes (trompeuse avec des classes déséquilibrées) |
| **Précision** | Parmi les positifs prédits, combien sont réellement positifs |
| **Rappel (recall)** | Parmi les vrais positifs, combien ont été trouvés |
| **F1-score** | Moyenne harmonique de la précision et du rappel |
| **Matrice de confusion** | Tableau des VP, FP, FN, VN |
| **ROC-AUC** | Capacité à séparer les classes pour tous les seuils (1 est parfait, 0,5 est le hasard) |

### Clustering
| Métrique | Signification |
|---|---|
| **Inertie** | Somme des carrés des distances au centroïde le plus proche ; sert à la **méthode du coude** (choisir k là où la courbe plie) |
| **Score de silhouette** | De −1 à 1 ; plus il est élevé, mieux les clusters sont séparés |

### Guide de lecture rapide
- Score d'entraînement élevé mais score de test faible -> **surapprentissage**.
- Les deux scores faibles -> **sous-apprentissage**.
- Utiliser la **validation croisée** pour confirmer que le résultat n'est pas dû à un découpage chanceux.

---

## 12. Modèles de code réutilisables

### 12.1 Fabrique de modèles (`core/models.py`)

```python
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC, SVR
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.cluster import KMeans

MODELS = {
    "classification": {
        "Logistic Regression": LogisticRegression,
        "KNN": KNeighborsClassifier,
        "Decision Tree": DecisionTreeClassifier,
        "Random Forest": RandomForestClassifier,
        "Naive Bayes": GaussianNB,
        "SVM": SVC,
        "Neural Network": MLPClassifier,
    },
    "regression": {
        "Linear Regression": LinearRegression,
        "KNN": KNeighborsRegressor,
        "Decision Tree": DecisionTreeRegressor,
        "Random Forest": RandomForestRegressor,
        "SVR": SVR,
        "Neural Network": MLPRegressor,
    },
    "clustering": {"K-Means": KMeans},
}

def build_model(task: str, name: str, **params):
    """Retourne un estimateur non entraîné pour la tâche et l'algorithme donnés."""
    return MODELS[task][name](**params)
```

### 12.2 Pipeline sans fuite de données

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y  # stratify uniquement pour la classification
)

numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())])
categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore"))])

preprocess = ColumnTransformer([
    ("num", numeric, numeric_columns),
    ("cat", categorical, categorical_columns),
])

pipe = Pipeline([("prep", preprocess), ("model", model)])
pipe.fit(X_train, y_train)      # le scaler et l'encodeur apprennent sur le TRAIN uniquement
score = pipe.score(X_test, y_test)
```

### 12.3 Validation croisée

```python
from sklearn.model_selection import cross_val_score
scores = cross_val_score(pipe, X, y, cv=5)   # 5 plis
print(scores.mean(), scores.std())
```

### 12.4 Sauvegarder et recharger un modèle

```python
import joblib
joblib.dump(pipe, "model.joblib")
pipe = joblib.load("model.joblib")
pipe.predict(new_data)
```

### 12.5 L'essentiel de Streamlit

```python
import streamlit as st

file = st.file_uploader("Importer un jeu de données", type=["csv", "xlsx", "json"])
if file:
    st.session_state["df"] = pd.read_csv(file)   # persiste entre les réexécutions de la page

df = st.session_state.get("df")
target = st.selectbox("Colonne cible", df.columns)
st.dataframe(df.head())
st.pyplot(fig)
st.download_button("Télécharger les résultats", data=csv_bytes, file_name="results.csv")
```

> **À retenir :** Streamlit réexécute tout le script à chaque interaction. Tout ce qui doit survivre va dans `st.session_state` ; les chargements lents passent derrière `@st.cache_data`.

### 12.6 Récupérer des données depuis des plateformes

| Source | Comment | Identifiants |
|---|---|---|
| **OpenML** | `sklearn.datasets.fetch_openml(...)` | Aucun |
| **Kaggle** | package Python `kaggle` | jeton d'API `kaggle.json` requis |
| **URL directe** | `pd.read_csv("https://...")` | Aucun |
| **Intégrés à sklearn** | `load_iris`, `load_wine`, `fetch_california_housing`... | Aucun |

---

## 13. Workflow Git et règles de travail

### Branches
- `main` : toujours stable, prête pour la démo.
- `develop` : branche d'intégration.
- `feature/US15-linear-regression` : une branche par story.

### Règles
1. Pas de push direct sur `main` ni sur `develop`.
2. Chaque fusion passe par une **pull request avec au moins une relecture**.
3. Des PR petites (moins de 300 lignes environ) sont relues plus vite.
4. Les messages de commit utilisent des préfixes : `feat:`, `fix:`, `docs:`, `test:`, `refactor:`
   Exemple : `feat: add KNN model to factory`.
5. Figer les versions des dépendances dans `requirements.txt` et tester sur un environnement virtuel neuf avant chaque démo.

### Commandes d'installation

```bash
git clone <url-du-depot> && cd PFM_python
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
pytest
```

---

## 14. Jeux de données pour les tests

| Jeu de données | Tâche | Source |
|---|---|---|
| **Iris** | Classification, clustering | sklearn |
| **Wine** | Classification | sklearn |
| **Breast Cancer** | Classification binaire | sklearn |
| **California Housing** | Régression | sklearn |
| **Diabetes** | Régression | sklearn |
| **Titanic** | Classification avec valeurs manquantes et colonnes catégorielles | Kaggle / OpenML |

Utilisez **au moins un jeu de données par type de tâche** (régression, classification, clustering), et gardez un jeu de données **sale** (Titanic) pour tester les fonctions de nettoyage.

---

## 15. Risques et solutions

| Risque | Solution |
|---|---|
| Effort sous-estimé | Vérifier la vélocité après le Sprint 1 ; abandonner d'abord les stories Could, puis Should |
| Bugs d'état dans Streamlit | Centraliser l'état dans `core/state.py` et documenter chaque clé |
| Fuite de données ou mauvaise évaluation | Utiliser des Pipelines ; un relecteur vérifie chaque PR de modèle |
| Algorithme incompatible avec les données (ex. colonnes texte dans SVM, valeurs négatives dans `MultinomialNB`) | Couche de validation avec des messages d'erreur clairs (T4) |
| Conflits de fusion | Séparation stricte `core/` et `pages/`, petites PR |
| Documentation laissée à la fin | La documentation fait partie de la DoD : chaque story livre la sienne |
| Un membre devient un goulot d'étranglement | Programmation en binôme sur le framework, le réseau de neurones et l'export |
| Modèles lents sur de gros jeux de données | Limiter la taille des jeux de données en démo ; prévenir l'utilisateur ; utiliser `st.cache_data` |
| API de plateformes indisponibles ou nécessitant des identifiants | Traiter comme une story Should ; garder toujours l'import manuel et les jeux d'exemple en solution de repli |

---

## 16. Installation et utilisation

### Prérequis
- **Python 3.11 ou plus récent** et **Git**.
- **Streamlit 1.40 ou plus récent** (les icônes et le menu de l'application en ont besoin) : `requirements.txt` contient `streamlit>=1.40`.
- Une connexion internet n'est nécessaire que pour les imports par URL et OpenML, et la première fois que vous chargez les jeux d'exemple `california_housing` ou `titanic` (ils sont téléchargés une fois, puis gardés en cache). Les autres jeux d'exemple fonctionnent hors ligne.

### Installation
```bash
git clone <url-du-depot>
cd PFM_python
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux : source .venv/bin/activate
pip install -r requirements.txt
```

### Lancer l'application
Lancez-la toujours **depuis la racine du projet** (le dossier qui contient `app.py`) :
```bash
streamlit run app.py
```
L'application s'ouvre dans votre navigateur à l'adresse `http://localhost:8501`.
Si la commande `streamlit` est introuvable, utilisez `python -m streamlit run app.py`. Si le port est occupé, ajoutez `--server.port 8502`.

### Lancer les tests
```bash
pytest
```
Pour voir quelles lignes de `core/` ne sont pas encore testées :
```bash
pip install pytest-cov
pytest --cov=core --cov-report=term-missing
```

### Utiliser l'application en 7 étapes

| Page | Ce que vous faites |
|---|---|
| **Data** | Importer un fichier CSV, Excel ou JSON, charger un jeu d'exemple, en récupérer un par URL ou depuis OpenML, ou saisir un petit tableau à la main. |
| **Explore** | Lire l'aperçu (dimensions, types, valeurs manquantes) et tracer des histogrammes, boxplots, nuages de points, une heatmap de corrélation ou un pairplot. |
| **Preprocess** | Traiter les valeurs manquantes et les outliers, encoder les catégories, normaliser les nombres, puis choisir la cible et les features et découper les données en jeux d'entraînement et de test. Chaque étape de nettoyage est listée dans la barre latérale et peut être annulée. |
| **Model** | Choisir un algorithme (la tâche est détectée à partir de la cible et peut être corrigée), régler ses hyperparamètres, l'entraîner, et lancer éventuellement une validation croisée k-fold. Un avertissement s'affiche quand le modèle surapprend. |
| **Results** | Voir les graphiques du modèle entraîné : matrice de confusion, courbe ROC et frontière de décision pour la classification. |
| **Export** | Télécharger le jeu de données nettoyé, les métriques (CSV ou Excel), les prédictions du jeu de test, le modèle entraîné et un rapport HTML ou PDF avec ses graphiques. |
| **Help** | Lire un guide rapide de chaque étape de l'application. Chaque algorithme a aussi une description d'une ligne sur la page Model. |

Le suivi de progression affiché en haut des pages se remplit au fur et à mesure que vous avancez de Data à Export. Quand une étape est terminée (import des données, découpage train/test), l'application ouvre automatiquement la page suivante. L'interrupteur **Go to the next step automatically** de la barre latérale désactive ce comportement ; un bouton **Continue to ...** en bas de chaque page permet alors de passer à l'étape suivante.

### Algorithmes

| Tâche | Algorithmes |
|---|---|
| Classification | Logistic Regression, KNN, Decision Tree, Random Forest, Naive Bayes, SVM, Neural Network |
| Régression | Linear Regression (simple et multiple), Polynomial Regression, KNN, Decision Tree, Random Forest, SVR, Neural Network |

Chaque modèle est un `Pipeline` scikit-learn (prétraitement, puis modèle). Les imputeurs, encodeurs et scalers sont appris sur le jeu d'entraînement uniquement : le jeu de test ne fuit jamais dans l'entraînement.

### Fichiers exportés

| Fichier | Contenu |
|---|---|
| `dataset.csv` | Le jeu de données après vos étapes de nettoyage |
| `<modèle>_metrics.csv` | Métriques sur le jeu de test, une par ligne |
| `<modèle>_results.xlsx` | Métriques, matrice de confusion, réglages du modèle, résumé du jeu de données et prédictions |
| `<modèle>_predictions.csv` | Features du jeu de test avec la cible réelle et la cible prédite |
| `<modèle>.joblib` | Le pipeline entraîné |
| `<modèle>_report.html` / `.pdf` | Un rapport avec les réglages, les métriques et les graphiques |
| `<modèle>_charts.zip` | Chaque graphique sélectionné sous forme d'image PNG |

Recharger un modèle exporté et prédire :
```python
import joblib

model = joblib.load("knn.joblib")
model.predict(new_data)   # new_data doit avoir les mêmes colonnes que les features d'entraînement
```

### Où vivent les données pendant que vous travaillez
Streamlit réexécute la page à chaque clic : tout ce qui doit survivre est donc gardé dans `st.session_state`. **Chaque clé est définie et documentée dans `core/state.py`.** N'inventez jamais une clé dans une page : ajoutez-la d'abord à ce fichier.

### Contribuer
- Travailler sur une branche par story et ouvrir une pull request (voir la [section 13](#13-workflow-git-et-règles-de-travail)).
- L'interface ne contient jamais de logique ML : les pages appellent `core/`, et `core/` n'importe jamais Streamlit (sauf `state.py` et `ui.py`).
- Écrire une docstring sur chaque fonction publique (ce qu'elle fait, ses arguments, ce qu'elle retourne, ce qu'elle lève) et ajouter un test dans `tests/`.
- Lancer `pytest` avant chaque push.

### Dépannage

| Problème | Solution |
|---|---|
| `ModuleNotFoundError: No module named 'core'` | Vous n'êtes pas à la racine du projet. Placez-vous dans le dossier qui contient `app.py` et relancez la commande. |
| `ImportError: cannot import name ... from 'core.state'` | Votre `core/state.py` local est obsolète. Lancez `git pull`. |
| Les couleurs du thème ne changent pas | Arrêtez Streamlit et relancez-le : `.streamlit/config.toml` n'est lu qu'au démarrage. |
| Une icône ne s'affiche pas ou une erreur parle d'une icône Material | Votre Streamlit est trop ancien : `pip install -U "streamlit>=1.40"`. |
| Une nouvelle page n'apparaît pas dans le menu | Ajoutez-la à la liste `PAGES` de `app.py` : le menu est construit à partir de cette liste. |
| Le chargement de `titanic` ou `california_housing` échoue | Vérifiez votre connexion internet (premier chargement uniquement). |

### Équipe

| Rôle | Spécialité | Membre |
|---|---|---|
| Dev A | Données et prétraitement | Asmae Akdi |
| Dev B | Modélisation | Adam Chaara |
| Dev C | Évaluation et visualisation | Yousra Saouiki |
| Dev D | Interface, export, documentation et QA | Hajar Tigharmte |

### Documentation complémentaire
- Tutoriel utilisateur : [`docs/tutorial.md`](docs/tutorial.md), également affiché dans l'onglet **Tutorial** de la page **Help**.
- Explications des algorithmes : `docs/algorithms/`, affichées dans l'onglet **Algorithms** de la page **Help**.

---

## 17. Checklist des livrables finaux

- [ ] Code source de l'application, propre et commenté
- [ ] Tous les algorithmes requis fonctionnent : linéaire (simple, polynomiale, multiple, logistique), arbre de décision, Naïve Bayes, SVM, Random Forest, KNN, K-Means, réseau de neurones
- [ ] Import, création et récupération de données depuis des plateformes
- [ ] Nettoyage, valeurs manquantes, normalisation
- [ ] Visualisations des données et des résultats
- [ ] Validation : métriques et validation croisée
- [ ] Export des résultats, des modèles entraînés et des graphiques
- [ ] Documentation du code (docstrings) et ce README
- [ ] Tutoriel utilisateur et explications des algorithmes
- [ ] Tests unitaires
- [ ] Artefacts des sprints : backlog, burndown charts, notes de revue et de rétrospective
- [ ] Rapport final et slides
- [ ] Démo en direct répétée