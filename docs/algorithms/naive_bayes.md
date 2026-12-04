# Naïve Bayes (`GaussianNB`)

**Task:** Supervised classification — predicts a discrete class label and class probabilities.

## How it works
Naïve Bayes uses **Bayes' theorem** to compute the probability of each class given the input features, making the **"naïve" assumption** that all features are independent of one another within each class.

For numeric features, `GaussianNB` models each feature in each class with a normal (Gaussian) distribution (mean and variance learned from the training set).

## Preprocessing & scaling
- **No scaling is needed** for `GaussianNB` because each feature's distribution is estimated independently.
- In this app, missing values are imputed and categorical columns are one-hot encoded inside the model pipeline without leaking test data.

## Key hyperparameter in the app
- `var_smoothing`: small fraction of the largest feature variance added to all variances for numerical stability (default `1e-9`). Increasing it can smooth noisy estimates on small datasets.

## Strengths and pitfalls
- **Strengths:** very fast to train and predict, works well with small datasets, outputs calibrated-style probabilities (`predict_proba`), and makes a strong baseline classifier.
- **Watch out for:** strongly correlated features violate the independence assumption and can degrade probability estimates; continuous features that are far from bell-shaped may fit less well. *(Note: `MultinomialNB` for count data is a different variant that rejects negative values and must not be standardized.)*
