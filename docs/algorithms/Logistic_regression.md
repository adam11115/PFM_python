# Logistic Regression (`LogisticRegression`)

**Task:** Supervised classification - despite its name, it predicts a class and its probability.

## How it works
Computes a linear score from the features and passes it through a **sigmoid** function, which gives a probability between 0 and 1. The class with the highest probability is the prediction. With more than two classes, the same idea is extended to one probability per class.

## Preprocessing & scaling
- **Scaling is needed:** the solver converges faster and the regularization treats all features fairly.
- Missing values and categories are handled inside the model pipeline, fitted on the training set only.

## Key hyperparameters in the app
- `C`: inverse of the regularization strength. A small `C` means a stronger penalty (simpler model); a large `C` means a weaker one.
- `max_iter`: maximum number of solver iterations. Increase it if you see a convergence warning.

## Strengths and pitfalls
- **Strengths:** fast, interpretable, outputs probabilities, a strong baseline.
- **Watch out for:** the decision boundary is linear, so it cannot separate classes that need a curved boundary. Highly correlated features make the coefficients hard to interpret. With imbalanced classes, look at F1 or recall, not only accuracy.