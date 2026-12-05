# Random Forest (`RandomForestClassifier` / `RandomForestRegressor`)

**Task:** Supervised classification or regression.

## How it works
Trains many decision trees, each on a random sample of the rows and a random subset of the features, then combines them: a vote for classification, an average for regression. Averaging many different trees cancels most of their individual errors. The Model page shows the feature importance.

## Preprocessing & scaling
- **No scaling is needed**, as for a single tree.
- Categories are one-hot encoded and missing values are imputed inside the model pipeline, fitted on the training set only.

## Key hyperparameters in the app
- `n_estimators`: number of trees. More trees are more stable but slower.
- `max_depth`: maximum depth of each tree. Limit it to reduce overfitting.

## Strengths and pitfalls
- **Strengths:** accurate on many problems, robust to outliers and noise, gives feature importance, needs little tuning.
- **Watch out for:** less interpretable than one tree, slower and heavier on large datasets, and the feature importance can favor features with many distinct values.