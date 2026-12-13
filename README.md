# ML Workbench

An interactive web application, written in Python, that guides you through a complete
machine learning analysis: **import** a dataset, **explore** and **clean** it, **train**
and **compare** models, **evaluate** them with proper validation, then **export** the
results and **predict** on new data. No code is needed to use it.

Built with Streamlit, pandas and scikit-learn as a Master's project
(module *Programmation avancée pour la data science*, Université Abdelmalek Essaadi,
FST Tanger, 2026-2027).

## Features

| Step | What you can do |
|---|---|
| **Import** | Upload a CSV, Excel or JSON file, load a sample dataset (iris, wine, breast cancer, diabetes, California housing, Titanic), fetch a file from a web link or from OpenML, or type a small table by hand |
| **Explore** | Dataset profile (rows, columns, duplicates, missing values), histogram, boxplot, bar plot, scatter plot, correlation heatmap, pairplot |
| **Prepare** | Remove duplicates, handle missing values (drop rows, mean, median, mode), handle outliers (IQR or z-score; remove or clip), encode categories, choose the target and the features, split into train and test sets (stratified if you wish). Every step can be undone |
| **Train** | Classification, regression and clustering with a hyperparameter form generated for each algorithm, optional k-fold cross-validation, and an overfitting warning |
| **Evaluate** | Metrics, confusion matrix, ROC curve, decision boundary, predicted-versus-actual plot, cross-validation scores, and a comparison table of all your experiments |
| **Export** | Cleaned dataset, metrics, predictions, Excel workbook, trained model, HTML and PDF reports, charts as PNG |
| **Predict** | Apply a saved or current model to new data and download the predictions |
| **Present** | A presentation view that walks through the data, the preparation, the comparison and the conclusion of the current session |

### Algorithms

| Task | Algorithms |
|---|---|
| Classification | Logistic Regression, KNN, Decision Tree, Random Forest, Naive Bayes, SVM, Neural Network (MLP) |
| Regression | Linear Regression (simple and multiple), Polynomial Regression, KNN, Decision Tree, Random Forest, SVR, Neural Network (MLP) |
| Clustering | K-Means, with the elbow method and silhouette score to choose K |

Scaling is applied automatically, inside the model pipeline, only for the algorithms that
need it (distance-based, margin-based and gradient-based models). Model-specific charts
are shown after training: decision tree plot, feature importance for Random Forest, and
loss curve for the neural network.

## Installation

You need Python 3.11 or newer.

```bash
git clone https://github.com/adam11115/PFM_python.git
cd PFM_python
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows (PowerShell)
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install the dependencies and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The application opens at <http://localhost:8501>.

## Quick tour

1. **Upload a file** or **Sample datasets** to load data (for example *iris*).
2. Open **Explore** to look at distributions and relationships.
3. Open **Prepare data**, clean the data, choose the **target** column and click
   **Split data**. The task (classification, regression) is detected from the target and
   can be changed on the Model page.
4. Open **Model**, pick an algorithm, adjust its hyperparameters and train. Train several
   models on the same split to compare them.
5. Open **Results** to read the metrics, the diagnostic charts and the **Compare
   experiments** tab.
6. Open **Export** to download results and the trained model, or **Predictions** to score
   new data with it.

The **Help** page contains a short guide for each step and an explanation of every
algorithm. Two details of the workspace are worth knowing: the **Resources** panel on the
right lists the pipeline steps, the runs and the files you produced, and **Undo last
step** in the sidebar reverts the last cleaning step.

For a clustering analysis, open **Model**, choose the *clustering* task and select the
columns to group. It needs no target and no train/test split.

## Project structure

```
app.py                  Entry point: navigation and workspace layout
pages/                  One file per page (Overview, Data, Explore, Preprocess, Model,
                        Results, Export, Help, Presentation, Predict)
components/             Reusable interface sections (preprocessing, clustering,
                        comparison, diagnostics, prediction...)
core/                   All the logic, with no interface code
  data_loader.py          loading files, samples, links and OpenML
  preprocessing.py        cleaning, encoding, scaling, task detection, splitting
  models.py               model factory: algorithms, hyperparameters, pipelines
  clustering.py           K-Means and the elbow method
  evaluation.py           metrics, cross-validation, comparison
  visualization.py        exploration and regression charts
  model_plots.py          model-specific charts
  classification_plots.py confusion matrix, ROC, decision boundary
  model_io.py             saving and loading models (.joblib)
  prediction.py           predictions on new data
  export.py, results_export.py   reports, workbooks, archives
  state.py                every key of the shared session state
docs/algorithms/        One Markdown note per algorithm, displayed in the Help page
data/sample/            Small example files
tests/                  Automated tests (pytest)
.streamlit/             Theme and styles
```

### Design principles

- **Pages never contain machine learning logic.** They call functions in `core/`, which
  can therefore be tested without a browser.
- **No data leakage by construction.** Each model is a scikit-learn `Pipeline`
  (imputation, encoding, scaling, then the model) fitted on the training set only. The
  same pipeline is saved and reloaded for prediction, so new raw data receives exactly
  the same transformations.
- **One source of truth for the session.** All the keys of `st.session_state` are declared
  in `core/state.py`, and anything computed from a previous dataset or split is
  invalidated automatically when the data changes.
- **One factory for all algorithms.** Adding an algorithm or a hyperparameter means
  editing one place in `core/models.py`; the Model page builds its form from it.

## Tests

```bash
pytest
```

The tests cover the logic in `core/` and several pages and components through Streamlit's
`AppTest`. They use small in-memory tables and the datasets bundled with scikit-learn, so
they need no network access.

## Limitations

- No automatic hyperparameter search yet: hyperparameters are set by hand in the form.
- Clustering is limited to K-Means, and the neural network is scikit-learn's MLP.
- Tabular data only, held in memory (links are limited to 50 MB); no images or free text.
- The session lives in the browser tab: there is no project saving between restarts, and
  the cleaning history keeps the last 20 steps.
- A `.joblib` file is a pickle: only load model files that come from a source you trust,
  and use the same library versions that produced them.

## Team

Asmae Akdi, Adam Chaara, Hajar Tigharmte and Yousra Saouiki, supervised by
Pr. Sanae Khali Issa. The work followed Scrum over five one-week sprints, with
user stories, branches and pull requests reviewed by teammates. The original project
plan is kept in [`Project_planning.md`](Project_planning.md).