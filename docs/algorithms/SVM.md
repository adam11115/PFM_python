# Support Vector Machine (`SVC` / `SVR`)

**Task:** Supervised classification (`SVC`) or regression (`SVR`).

## How it works
For classification, it finds the boundary with the **largest margin** between the classes; only the points closest to the boundary (the support vectors) matter. A **kernel** lets it draw curved boundaries by working in a higher-dimensional space. For regression, `SVR` fits a function that keeps most points inside a tolerance tube.

## Preprocessing & scaling
- **Scaling is needed:** the kernel uses distances, so large-range features would dominate.
- Categories are one-hot encoded and missing values are imputed inside the model pipeline, fitted on the training set only.

## Key hyperparameters in the app
- `kernel`: shape of the boundary (linear, RBF, polynomial).
- `C`: penalty for errors. A large `C` fits the training data tightly (risk of overfitting); a small `C` allows a wider margin.
- `gamma`: how far the influence of one point reaches with the RBF kernel. A large `gamma` gives a very wiggly boundary.

## Strengths and pitfalls
- **Strengths:** powerful on small and medium datasets, works well with many features.
- **Watch out for:** slow on large datasets, sensitive to the choice of `C` and `gamma`, and it does not give probabilities directly.