# K-Nearest Neighbors (`KNeighborsClassifier` / `KNeighborsRegressor`)

**Task:** Supervised classification or regression.

## How it works
There is no real training step: the model stores the training data. To predict a new row, it finds the `k` closest training rows and takes a majority vote of their classes (classification) or the average of their values (regression).

## Preprocessing & scaling
- **Scaling is needed:** distances are dominated by features with large numeric ranges.
- Categories are one-hot encoded and missing values are imputed inside the model pipeline, fitted on the training set only.

## Key hyperparameters in the app
- `n_neighbors` (`k`): number of neighbors. A small `k` follows the noise (overfitting); a large `k` smooths too much (underfitting). For two classes, an odd `k` avoids ties.
- `metric`: how distance is measured (for example Euclidean or Manhattan).

## Strengths and pitfalls
- **Strengths:** simple, no training time, handles curved boundaries naturally.
- **Watch out for:** prediction is slow on large datasets, it suffers when there are many features, and irrelevant features hurt the distances.