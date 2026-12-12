# Polynomial Regression (`PolynomialFeatures` + `LinearRegression`)

**Task:** Supervised regression - predicts a continuous number, and can follow curves.

## How it works
Adds powers of the features (x squared, x cubed, ...) and then fits an ordinary linear regression on them. The model is still linear in its coefficients, but the fitted line can bend.

## Preprocessing & scaling
- Scale the features: high powers of large numbers become huge and make the fit unstable.
- Missing values and categories are handled inside the model pipeline, fitted on the training set only.

## Key hyperparameters in the app
- `degree`: the highest power added. Degree 1 is plain linear regression; 2 or 3 is usually enough.

## Strengths and pitfalls
- **Strengths:** captures simple curved relationships while staying easy to explain.
- **Watch out for:** a high degree overfits quickly (very good train score, poor test score). It can also behave wildly outside the range of the training data. The number of generated columns grows fast with several features.