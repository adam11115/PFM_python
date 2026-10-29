# ML Analysis Application: Project Plan and Team Guide

> A Python application that lets a user **import, explore, clean, model, evaluate, visualize and export** the results of a dataset, using the classic Machine Learning algorithms.
> This README is both the **Scrum plan** (5 weeks, team of 4) and the **technical handbook** (every concept and tool you need).

---

## Table of Contents

1. [Project overview](#1-project-overview)
2. [Assumptions and questions to clarify first](#2-assumptions-and-questions-to-clarify-first)
3. [Tech stack](#3-tech-stack)
4. [Architecture](#4-architecture)
5. [Scrum framework for this team](#5-scrum-framework-for-this-team)
6. [Product Backlog](#6-product-backlog)
7. [Sprint plan (5 weeks)](#7-sprint-plan-5-weeks)
8. [Variant: 4-week plan](#8-variant-4-week-plan)
9. [Technical knowledge: glossary and concepts](#9-technical-knowledge-glossary-and-concepts)
10. [Algorithm cheat sheet](#10-algorithm-cheat-sheet)
11. [Evaluation metrics](#11-evaluation-metrics)
12. [Code patterns you will reuse](#12-code-patterns-you-will-reuse)
13. [Git workflow and team rules](#13-git-workflow-and-team-rules)
14. [Datasets for testing](#14-datasets-for-testing)
15. [Risks and mitigations](#15-risks-and-mitigations)
16. [Installation and usage (to complete)](#16-installation-and-usage-to-complete)
17. [Final deliverables checklist](#17-final-deliverables-checklist)

---

## 1. Project overview

### Goal
Give students hands-on experience in programming and machine learning by building a **versatile Python application** that analyses a qualitative or quantitative dataset.

### Required algorithms
| Family | Algorithms |
|---|---|
| Linear models | Simple, polynomial, multiple and logistic regression |
| Trees | Decision tree, Random Forest |
| Probabilistic | Naive Bayes |
| Margin-based | Support Vector Machine (SVM) |
| Distance-based | K-Nearest Neighbors (KNN), K-Means |
| Deep learning | Artificial neural networks (MLP) |

### Key features requested

| # | Feature | What it means concretely |
|---|---|---|
| 1 | **Intuitive user interface** | Create, import or fetch a dataset from a platform |
| 2 | **Data representation** | Clear and explicit charts of the dataset |
| 3 | **Data management** | Cleaning, missing values, normalisation |
| 4 | **ML algorithms** | All algorithms above, user picks the best one |
| 5 | **Model validation** | Metrics and cross-validation for reliable results |
| 6 | **Results visualization** | Charts and tables that make performance readable |
| 7 | **Export** | Results, trained models and charts |
| 8 | **Documentation and tutorials** | Code docs, user tutorial, explanation of each algorithm |

---

## 2. Assumptions and questions to clarify first

**Assumptions of this plan**
- Team of **4 students**, about **12 to 15 hours per week each** (roughly 50 to 60 team-hours per week).
- **5 one-week sprints** (a 4-week variant is in [section 8](#8-variant-4-week-plan)).
- The algorithms are used through **scikit-learn**.

**Ask your instructor before Sprint 1**
1. Does "implement the algorithms" mean *use a library* or *code them from scratch*?
   If from scratch: add about 40% to the estimates, and start with linear regression, KNN and K-Means (the easiest to code by hand).
2. Is there a required GUI technology (Tkinter, PyQt, web)?
3. What are the deliverables (code, report, demo, slides) and the deadline?
4. Is Keras/TensorFlow/PyTorch allowed for the neural network, or is scikit-learn's MLP enough?

---

## 3. Tech stack

| Purpose | Tool | Why |
|---|---|---|
| Language | **Python 3.11** | Standard for ML |
| UI | **Streamlit** | Fastest way to build an interactive data app; much quicker than Tkinter or PyQt |
| Data | **pandas, numpy** | Tables and numeric arrays |
| ML | **scikit-learn** | All required algorithms with one consistent API |
| Charts | **matplotlib, seaborn, plotly** | Static and interactive plots |
| Model saving | **joblib** | Save and reload trained models |
| Excel I/O | **openpyxl** | Read and write `.xlsx` |
| Testing | **pytest** | Unit tests |
| Quality | **ruff or flake8, black** | Linting and formatting |
| Collaboration | **Git + GitHub**, GitHub Projects or Trello | Code and Scrum board |

---

## 4. Architecture

```
ml_app/
├── app.py                  # Streamlit entry point (navigation)
├── pages/
│   ├── 1_Data.py           # import / create / fetch dataset
│   ├── 2_Explore.py        # charts and statistics
│   ├── 3_Preprocess.py     # cleaning, encoding, scaling
│   ├── 4_Model.py          # choose algorithm and hyperparameters
│   ├── 5_Results.py        # metrics and result plots
│   ├── 6_Export.py         # export results, models, report
│   └── 7_Help.py           # tutorials and algorithm explanations
├── core/                   # ALL the logic lives here (no UI code)
│   ├── data_loader.py      # CSV / Excel / JSON / OpenML / Kaggle / manual
│   ├── preprocessing.py    # missing values, encoding, scaling, outliers
│   ├── models.py           # model factory: name -> sklearn estimator + params
│   ├── evaluation.py       # metrics, cross-validation, comparison
│   ├── visualization.py    # all plotting functions
│   ├── export.py           # CSV, joblib, PNG, PDF/HTML
│   └── state.py            # central definition of st.session_state keys
├── docs/                   # algorithm explanations, tutorial, screenshots
├── tests/                  # pytest unit tests for core/
├── data/sample/            # small datasets for demos and tests
├── requirements.txt
└── README.md
```

### Two design rules
1. **The UI never contains ML logic.** `pages/` only calls `core/`. This makes the code testable and lets four people work in parallel without merge conflicts.
2. **Task type is detected automatically.** After the user picks a target column, the app shows only compatible algorithms:

| Target column | Task | Algorithms offered |
|---|---|---|
| Continuous number | **Regression** | Linear (simple/multiple/polynomial), Tree, Forest, SVR, KNN, MLP |
| Categorical or few distinct values | **Classification** | Logistic, Tree, Forest, Naive Bayes, SVM, KNN, MLP |
| None selected | **Clustering** | K-Means |

### Data flow

```
Import data -> Explore -> Preprocess -> Split train/test -> Choose model -> Train
                                                                              |
                         Export  <-  Visualize results  <-  Evaluate  <-------+
```

---

## 5. Scrum framework for this team

### 5.1 Vocabulary

| Term | Meaning for you |
|---|---|
| **Product Backlog** | Ordered list of everything the app must do |
| **User Story** | "As a *[user]*, I want *[feature]* so that *[benefit]*" |
| **Story Points** | Relative effort estimate (Fibonacci: 1, 2, 3, 5, 8). Not hours |
| **Sprint** | Fixed 1-week iteration that ends with a working increment |
| **Sprint Backlog** | Stories chosen for the current sprint, split into tasks |
| **Velocity** | Points actually completed in a sprint, used to predict the next ones |
| **Increment** | The working, demo-able app at the end of a sprint |
| **Definition of Ready (DoR)** | A story can enter a sprint only if it has acceptance criteria, an estimate and no blocking dependency |
| **Definition of Done (DoD)** | Checklist a story must pass to count as finished |
| **Burndown chart** | Remaining points plotted against time |
| **MoSCoW** | Priority labels: **M**ust, **S**hould, **C**ould, **W**on't |
| **Walking skeleton** | A very thin end-to-end version (import -> process -> model -> result) built first, then thickened |
| **Epic** | A group of related stories (e.g. "Preprocessing") |
| **Spike** | A short time-boxed investigation (e.g. "can we call the Kaggle API?") |
| **Technical debt** | Shortcuts that will cost time later |

### 5.2 Roles (all 4 still write code)

| Role | Responsibility |
|---|---|
| **Product Owner (PO)** | Owns priorities and acceptance criteria; speaks for the instructor and the users |
| **Scrum Master (SM)** | Runs ceremonies, removes blockers, protects the process |
| **Developers** | All four members (the PO and SM also develop) |

**Rotate PO and SM every sprint** so everyone experiences both roles. With 4 people, the PO and SM are two different people each sprint, and the other two are full-time developers that sprint. By Sprint 4, everyone has held a role.

### 5.3 Ceremonies

| Ceremony | When | Duration | Output |
|---|---|---|---|
| **Sprint Planning** | Day 1 | 1 h | Sprint goal and sprint backlog |
| **Daily Scrum** | Every day (async in chat is fine) | 15 min | "Yesterday / today / blockers" |
| **Backlog Refinement** | Mid-sprint | 30 min | Next stories clarified and estimated |
| **Sprint Review** | Last day | 30 min | Live demo of the increment |
| **Retrospective** | Last day | 30 min | *Keep / Stop / Try* actions |

### 5.4 Definition of Done (copy this into your board)

- [ ] Code works and does not crash on the sample datasets
- [ ] Merged through a **pull request reviewed by another member**
- [ ] Core logic in `core/` has at least one **unit test**
- [ ] Functions and classes have **docstrings**
- [ ] A short explanation of the feature is added to `docs/` or the tutorial
- [ ] The story was **demoed** at the Sprint Review

### 5.5 Suggested specialization (everyone helps everywhere)

| Member | Focus |
|---|---|
| **Dev A: Data and Preprocessing** | Ingestion, cleaning, encoding, scaling, platform import |
| **Dev B: Modeling** | Model framework, algorithms, hyperparameters, neural network |
| **Dev C: Evaluation and Visualization** | Metrics, cross-validation, exploration charts, result plots, comparison |
| **Dev D: UI, Export, Docs and QA** | Navigation and UX, export, unit tests, README, tutorials, final demo |

**Pair-program** the hardest stories: the model framework, the neural network, and the report export. With 4 people, you can also run **two pairs** on the biggest stories, or have one person act as a dedicated code reviewer each sprint.

### 5.6 Team board

Columns: `Backlog` -> `Sprint Backlog` -> `In Progress` -> `Review` -> `Done`.
Keep one **burndown chart per sprint**; together with the review notes and retrospective actions, it is excellent material for your final report.

---

## 6. Product Backlog

**Total: about 150 points.** The **Must** stories alone (about 105 points) already satisfy every item of the project description.

| Epic | ID | Story | Pts | MoSCoW |
|---|---|---|---|---|
| **E1 Ingestion** | US1 | Import CSV / Excel / JSON | 3 | M |
| | US2 | Load sample datasets (sklearn / OpenML) | 2 | M |
| | US3 | Fetch from a platform (Kaggle API / OpenML / URL) | 5 | S |
| | US4 | Create a dataset manually (editable table) | 3 | S |
| **E2 Exploration** | US5 | Overview: shape, dtypes, `describe`, missing % | 3 | M |
| | US6 | Univariate charts: histogram, boxplot, bar | 3 | M |
| | US7 | Bivariate / multivariate: scatter, correlation heatmap, pairplot | 5 | M |
| **E3 Preprocessing** | US8 | Missing values (drop / mean / median / mode) | 3 | M |
| | US9 | Duplicates and outliers (IQR, z-score) | 3 | S |
| | US10 | Categorical encoding (one-hot, ordinal) | 3 | M |
| | US11 | Scaling (standard, min-max) | 2 | M |
| | US12 | Target and feature selection, train/test split | 3 | M |
| | US13 | Step history, undo and reset | 3 | S |
| **E4 Algorithms** | US14 | Model framework (factory + dynamic hyperparameter form) | 5 | M |
| | US15 | Linear regression: simple, multiple, polynomial | 5 | M |
| | US16 | Logistic regression | 3 | M |
| | US17 | K-Nearest Neighbors | 2 | M |
| | US18 | Decision tree (+ tree plot) | 3 | M |
| | US19 | Naive Bayes | 2 | M |
| | US20 | SVM (linear, RBF, polynomial kernels) | 3 | M |
| | US21 | Random Forest (+ feature importance) | 3 | M |
| | US22 | K-Means (+ elbow method) | 3 | M |
| | US23 | Neural network (MLP) | 5 | M |
| **E5 Validation** | US24 | Regression metrics (MAE, MSE, RMSE, R²) | 2 | M |
| | US25 | Classification metrics + confusion matrix | 3 | M |
| | US26 | Cross-validation (k-fold) | 3 | M |
| | US27 | Clustering metrics (silhouette, inertia) | 2 | M |
| | US28 | Model comparison table | 3 | S |
| | US29 | Hyperparameter tuning (GridSearchCV) | 5 | C |
| **E6 Result viz** | US30 | Regression plots: fit line, residuals, predicted vs actual | 3 | M |
| | US31 | Classification plots: confusion heatmap, ROC, 2D decision boundary | 5 | S |
| | US32 | Cluster plot (PCA to 2D) | 3 | M |
| | US33 | Learning curve / neural-network loss curve | 3 | C |
| **E7 Export** | US34 | Export results to CSV / Excel | 2 | M |
| | US35 | Export and import a trained model (joblib) | 3 | M |
| | US36 | Export charts (PNG) + PDF/HTML report | 5 | S |
| | US37 | Predict on new data | 3 | S |
| **E8 Documentation** | US38 | README, install guide, docstrings | 3 | M |
| | US39 | In-app algorithm explanation pages | 5 | M |
| | US40 | User tutorial (steps + screenshots or video) | 5 | M |
| **E9 Technical** | T1 | Repo, virtual environment, branching, lint | 3 | M |
| | T2 | UI skeleton and navigation | 3 | M |
| | T3 | Unit tests for `core/` | 5 | S |
| | T4 | Error handling and UX polish | 3 | M |
| | T5 | Final demo, report, slides | 3 | M |

### Example of a well-written story (use this format)

> **US8: Missing values**
> *As a user, I want to choose how missing values are handled for each column, so that my model can train without errors.*
>
> **Acceptance criteria**
> - The UI lists columns with missing values and their percentage.
> - I can choose drop rows / mean / median / mode per column.
> - After applying, the overview shows 0 missing values for that column.
> - Mean and median are only offered for numeric columns.

---

## 7. Sprint plan (5 weeks)

| Sprint | Week | Theme | Points |
|---|---|---|---|
| 1 | Week 1 | Foundations and walking skeleton | 29 |
| 2 | Week 2 | Data management and exploration | 30 |
| 3 | Week 3 | Core algorithms and validation | 30 |
| 4 | Week 4 | Neural network, comparison, export (**feature freeze**) | 30 |
| 5 | Week 5 | Polish, documentation, delivery | 31 |

### Sprint 1 (Week 1): Foundations and walking skeleton
**Goal:** import a CSV, see an overview, train one model, see a metric.
**Stories:** T1, T2, US1, US2, US5, US12, US14, US15, US24

| Dev | Work |
|---|---|
| **A** | US1 and US2 loaders, US5 overview |
| **B** | US14 model factory, US15 linear regression (simple, multiple, polynomial via `PolynomialFeatures`) |
| **C** | US24 regression metrics, US12 target/feature selection and split |
| **D** | T1 repo, lint, Git rules, board; T2 UI skeleton and navigation |

- **Everyone also learns:** Git flow, pandas basics, the scikit-learn `fit` / `predict` API.
- **Demo:** end-to-end flow on the California Housing dataset.
- **Velocity check:** compare completed points with 29. If the gap is above 20%, re-plan the next sprints. With 4 people, you may well exceed 29: if so, pull **Should** stories forward from later sprints.

### Sprint 2 (Week 2): Data management and exploration
**Goal:** a user can clean and visualize any dataset.
**Stories:** US4, US6, US7, US8, US9, US10, US11, US13, US16, US17

| Dev | Work |
|---|---|
| **A** | US8, US9, US10, US11: missing values, outliers, encoding, scaling |
| **B** | US16 logistic regression, US17 KNN; plug the preprocessing output into models |
| **C** | US6 and US7 exploration charts |
| **D** | US13 step history with undo, US4 manual dataset, state management in `core/state.py` |

- **Demo:** Titanic dataset: clean, encode, scale, then classify with logistic regression and KNN.
- **Main risk:** Streamlit state handling. Keep everything in `st.session_state`, with keys documented in `core/state.py`.

### Sprint 3 (Week 3): Core algorithms and validation
**Goal:** all classic supervised algorithms plus K-Means, with metrics.
**Stories:** US18, US19, US20, US21, US22, US25, US26, US27, US30, US31

| Dev | Work |
|---|---|
| **A** | US22 K-Means, US27 clustering metrics, US19 Naive Bayes, task-type auto-detection |
| **B** | US18 decision tree, US20 SVM, US21 Random Forest |
| **C** | US25 classification metrics, US26 cross-validation, US30 regression plots |
| **D** | US31 classification plots (confusion heatmap, ROC, decision boundary); start unit tests for `core/` |

- **Demo:** Iris and Breast Cancer datasets with every algorithm, with metric tables and plots.

### Sprint 4 (Week 4): Neural network, comparison, export
**Goal:** feature-complete app.
**Stories:** US23, US28, US32, US33, US34, US35, US37, T3, US38

| Dev | Work |
|---|---|
| **A** | US37 predict on new data, US35 model export/import |
| **B** | US23 MLP, US33 loss curve |
| **C** | US28 comparison table, US32 cluster plot |
| **D** | US34 results export, T3 unit tests, US38 README |

- **Demo:** compare 5 or more models on one dataset, export the best one, reload it and predict.
- **Hard rule:** **feature freeze** at the end of this sprint. After it, only bug fixes, docs and polish.

### Sprint 5 (Week 5): Polish, documentation, delivery
**Goal:** a presentable, documented product.
**Stories:** US36, US39, US40, US3, US29, T4, T5

| Dev | Work |
|---|---|
| **A** | US3 platform import, T4 error handling for data and preprocessing |
| **B** | US29 GridSearch, review all algorithm explanations |
| **C** | US36 report export (PDF/HTML), T4 error handling for models and results |
| **D** | US40 tutorial, T5 final report and slides, UX polish |
| **All** | US39 (each person documents the algorithms they implemented), bug bash, rehearse the final demo |

- **First to drop if time runs out:** US3 and US29.
- **Note:** with 4 people, the 5-week plan has extra buffer. Use it for testing and documentation rather than adding new features.

### Retrospective template (every sprint)

| Keep doing | Stop doing | Try next sprint |
|---|---|---|
| ... | ... | ... |

---

## 8. Variant: 4-week plan

With a team of 4, this variant is realistic. The extra capacity (about 35 to 40 points per sprint) absorbs the merged sprints.

- Remove all **Could** items (US29, US33) and the **Should** stories US3, US4, US36 (about 25 points saved).
- **Merge Sprints 4 and 5.** Keep the Sprint 4 stories, and do documentation (US38 to US40), T4 and T5 continuously from Sprint 2 onwards.
- Start the tutorial draft in Sprint 3.

---

## 9. Technical knowledge: glossary and concepts

### 9.1 Core machine-learning vocabulary

| Term | Explanation |
|---|---|
| **Supervised learning** | Learning from labeled examples. Splits into **regression** (predict a number) and **classification** (predict a class) |
| **Unsupervised learning** | No labels; the algorithm finds structure (e.g. **clustering** with K-Means) |
| **Feature (X)** | An input column |
| **Target (y)** | The column you want to predict |
| **Train/test split** | Usually 80/20. Train to learn, test to evaluate on **unseen** data |
| **Overfitting** | The model memorizes the training data and performs badly on new data |
| **Underfitting** | The model is too simple to capture the pattern |
| **Bias-variance trade-off** | Simple models have high bias; complex models have high variance |
| **Hyperparameter** | A setting you choose *before* training (e.g. `k` in KNN) |
| **Parameter** | A value *learned* during training (e.g. regression coefficients) |
| **Cross-validation (k-fold)** | Split data into k parts, train k times each time testing on a different part, average the scores. More reliable than a single split |
| **Data leakage** | Information from the test set leaking into training (e.g. fitting a scaler on the full dataset before splitting). **Always fit scalers and encoders on train only**, then transform test |
| **Pipeline** | Chains preprocessing and model so steps are applied consistently |
| **Imbalanced classes** | One class is much rarer. Accuracy becomes misleading; use F1 or recall |
| **Regularization** | A penalty that discourages overly complex models (parameter `C` or `alpha`) |
| **Feature importance** | A score of how much each feature contributes to a model's predictions |
| **Epoch / iteration** | One pass over the training data (neural networks) |
| **Loss function** | The quantity a model tries to minimize during training |
| **Learning rate** | Size of each update step during training |

### 9.2 Data preparation

| Topic | Explanation |
|---|---|
| **Imputation** | Filling missing values: mean or median for numbers, mode for categories |
| **Outliers** | Extreme values. **IQR rule:** a value is an outlier if below Q1 − 1.5·IQR or above Q3 + 1.5·IQR. **Z-score rule:** \|z\| > 3 |
| **Standardization** | (x − mean) / std. Result: mean 0, standard deviation 1 |
| **Normalization (min-max)** | Rescale to [0, 1] |
| **One-hot encoding** | One binary column per category. Careful with columns that have many distinct values |
| **Ordinal / label encoding** | Integers for *ordered* categories (e.g. low < medium < high) |
| **Multicollinearity** | Highly correlated features; hurts interpretation of linear and logistic regression |
| **Qualitative data** | Categories (colour, country). Must be encoded |
| **Quantitative data** | Numbers (age, price). Can be continuous or discrete |

### 9.3 Which algorithms need scaling?

| Need scaling | Do not need scaling |
|---|---|
| KNN, SVM, K-Means, MLP, logistic regression | Decision tree, Random Forest, Naive Bayes (Gaussian) |

---

## 10. Algorithm cheat sheet

| Algorithm | Task | scikit-learn class | Key hyperparameters | Notes and pitfalls |
|---|---|---|---|---|
| Simple / multiple linear regression | Regression | `LinearRegression` | none | "Simple" means one feature. Sensitive to outliers |
| Polynomial regression | Regression | `PolynomialFeatures` + `LinearRegression` | `degree` | A high degree causes overfitting |
| Logistic regression | **Classification** (despite the name) | `LogisticRegression` | `C`, `penalty` | Needs scaling, outputs probabilities |
| Decision tree | Both | `DecisionTreeClassifier` / `Regressor` | `max_depth`, `min_samples_split` | Overfits easily; readable; no scaling needed |
| Random Forest | Both | `RandomForestClassifier` / `Regressor` | `n_estimators`, `max_depth` | Many trees averaged; gives feature importance |
| Naive Bayes | Classification | `GaussianNB` (continuous), `MultinomialNB` (counts) | `var_smoothing`, `alpha` | Assumes independent features. `MultinomialNB` rejects negative values, so do not standardize for it |
| SVM | Both | `SVC`, `SVR` | `kernel`, `C`, `gamma` | Needs scaling; slow on large data |
| KNN | Both | `KNeighborsClassifier` / `Regressor` | `n_neighbors`, `metric` | Needs scaling; slow at prediction time |
| K-Means | Clustering | `KMeans` | `n_clusters`, `n_init` | Needs scaling. Choose k with the elbow method or silhouette |
| Neural network (MLP) | Both | `MLPClassifier` / `MLPRegressor` | `hidden_layer_sizes`, `activation`, `learning_rate_init`, `max_iter` | Needs scaling. Start with scikit-learn's MLP; Keras is optional |

### How each algorithm works (one-liners for your in-app help pages)

- **Linear regression:** fits the straight line (or hyperplane) that minimizes squared errors.
- **Polynomial regression:** adds powers of the features (x², x³...) then fits a linear model, so it can learn curves.
- **Logistic regression:** applies a sigmoid to a linear score to output a probability between 0 and 1.
- **Decision tree:** asks a sequence of yes/no questions on features to split the data into pure groups.
- **Random Forest:** trains many trees on random subsets of data and features, then votes or averages.
- **Naive Bayes:** uses Bayes' theorem with the "naive" assumption that features are independent.
- **SVM:** finds the boundary with the **largest margin** between classes; kernels let it draw curved boundaries.
- **KNN:** predicts from the k closest training points.
- **K-Means:** repeatedly assigns points to the nearest centroid and recomputes the centroids.
- **MLP:** layers of connected neurons trained by **backpropagation** and gradient descent.

---

## 11. Evaluation metrics

### Regression
| Metric | Meaning |
|---|---|
| **MAE** | Average absolute error, easy to read, same unit as the target |
| **MSE / RMSE** | Squared error and its root; penalizes large errors more |
| **R²** | Share of variance explained. 1 is perfect, 0 is no better than predicting the mean |

### Classification
| Metric | Meaning |
|---|---|
| **Accuracy** | Share of correct predictions (misleading with imbalanced classes) |
| **Precision** | Of the predicted positives, how many are truly positive |
| **Recall** | Of the real positives, how many were found |
| **F1-score** | Harmonic mean of precision and recall |
| **Confusion matrix** | Table of TP, FP, FN, TN |
| **ROC-AUC** | Ability to separate classes across all thresholds (1 is perfect, 0.5 is random) |

### Clustering
| Metric | Meaning |
|---|---|
| **Inertia** | Sum of squared distances to the nearest centroid; used for the **elbow method** (pick k where the curve bends) |
| **Silhouette score** | From −1 to 1; higher means well-separated clusters |

### Quick reading guide
- Train score high but test score low -> **overfitting**.
- Both scores low -> **underfitting**.
- Use **cross-validation** to confirm the result is not a lucky split.

---

## 12. Code patterns you will reuse

### 12.1 Model factory (`core/models.py`)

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
    """Return an unfitted estimator for the given task and algorithm name."""
    return MODELS[task][name](**params)
```

### 12.2 Pipeline without data leakage

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y  # stratify only for classification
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
pipe.fit(X_train, y_train)      # scaler/encoder learn from TRAIN only
score = pipe.score(X_test, y_test)
```

### 12.3 Cross-validation

```python
from sklearn.model_selection import cross_val_score
scores = cross_val_score(pipe, X, y, cv=5)   # 5-fold
print(scores.mean(), scores.std())
```

### 12.4 Save and reload a model

```python
import joblib
joblib.dump(pipe, "model.joblib")
pipe = joblib.load("model.joblib")
pipe.predict(new_data)
```

### 12.5 Streamlit essentials

```python
import streamlit as st

file = st.file_uploader("Upload a dataset", type=["csv", "xlsx", "json"])
if file:
    st.session_state["df"] = pd.read_csv(file)   # persists between page reruns

df = st.session_state.get("df")
target = st.selectbox("Target column", df.columns)
st.dataframe(df.head())
st.pyplot(fig)
st.download_button("Download results", data=csv_bytes, file_name="results.csv")
```

> **Remember:** Streamlit re-runs the whole script on every interaction. Anything that must survive goes into `st.session_state`; slow loading goes behind `@st.cache_data`.

### 12.6 Fetching data from platforms

| Source | How | Credentials |
|---|---|---|
| **OpenML** | `sklearn.datasets.fetch_openml(...)` | None |
| **Kaggle** | `kaggle` Python package | `kaggle.json` API token required |
| **Direct URL** | `pd.read_csv("https://...")` | None |
| **sklearn built-in** | `load_iris`, `load_wine`, `fetch_california_housing`... | None |

---

## 13. Git workflow and team rules

### Branches
- `main`: always stable, demo-ready.
- `develop`: integration branch.
- `feature/US15-linear-regression`: one branch per story.

### Rules
1. No direct push to `main` or `develop`.
2. Every merge goes through a **pull request with at least one review**.
3. Small PRs (under about 300 lines) are reviewed faster.
4. Commit messages use prefixes: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`
   Example: `feat: add KNN model to factory`.
5. Pin dependencies in `requirements.txt` and test on a fresh virtual environment before each demo.

### Setup commands

```bash
git clone <repo-url> && cd ml_app
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
pytest
```

---

## 14. Datasets for testing

| Dataset | Task | Source |
|---|---|---|
| **Iris** | Classification, clustering | sklearn |
| **Wine** | Classification | sklearn |
| **Breast Cancer** | Binary classification | sklearn |
| **California Housing** | Regression | sklearn |
| **Diabetes** | Regression | sklearn |
| **Titanic** | Classification with missing values and categorical columns | Kaggle / OpenML |

Use **at least one dataset per task type** (regression, classification, clustering), and keep one **messy dataset** (Titanic) to test the cleaning features.

---

## 15. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Effort underestimated | Check velocity after Sprint 1; drop Could, then Should, stories |
| Streamlit state bugs | Centralize state in `core/state.py` and document every key |
| Data leakage or wrong evaluation | Use Pipelines; a reviewer checks every model PR |
| Incompatible algorithm and data (e.g. text columns in SVM, negatives in `MultinomialNB`) | Validation layer with clear error messages (T4) |
| Merge conflicts | Strict `core/` vs `pages/` separation, small PRs |
| Documentation left to the end | Docs are part of the DoD, so each story ships its own |
| One member becomes a bottleneck | Pair programming on the framework, neural network and export |
| Slow models on big datasets | Limit dataset size in demos; warn users; use `st.cache_data` |
| Platform APIs unavailable or need credentials | Treat as a Should story; always keep manual upload and sample data as a fallback |

---

## 16. Installation and usage (to complete)

> Fill this section as the project progresses (it is part of story US38).

- **Requirements:** Python 3.11+
- **Install:** see [Setup commands](#setup-commands)
- **Run:** `streamlit run app.py`
- **User guide:** `docs/tutorial.md`
- **Algorithm explanations:** `docs/algorithms/`
- **Team:** *(names and roles)*

---

## 17. Final deliverables checklist

- [ ] Application source code, clean and commented
- [ ] All required algorithms working: linear (simple, polynomial, multiple, logistic), decision tree, Naive Bayes, SVM, Random Forest, KNN, K-Means, neural network
- [ ] Data import, creation and platform fetching
- [ ] Cleaning, missing values, normalization
- [ ] Data and results visualizations
- [ ] Validation: metrics and cross-validation
- [ ] Export of results, trained models and charts
- [ ] Code documentation (docstrings) and this README
- [ ] User tutorial and algorithm explanations
- [ ] Unit tests
- [ ] Sprint artifacts: backlog, burndown charts, review and retrospective notes
- [ ] Final report and slides
- [ ] Rehearsed live demo
