# Decision Tree (`DecisionTreeClassifier` / `DecisionTreeRegressor`)

**Task:** Supervised classification or regression.

## How it works
Asks a sequence of yes/no questions about the features ("is petal length below 2.5?") and splits the data into groups that are as pure as possible. Each leaf gives the prediction: the majority class, or the average value for regression. The Model page can draw the tree.

## Preprocessing & scaling
- **No scaling is needed:** a split only compares one feature with a threshold.
- Categories are one-hot encoded and missing values are imputed inside the model pipeline, fitted on the training set only.

## Key hyperparameters in the app
- `max_depth`: maximum number of questions in a row. The main tool against overfitting.
- `min_samples_split`: minimum number of rows needed to split a node.

## Strengths and pitfalls
- **Strengths:** easy to read and explain, handles mixed feature types, captures non-linear patterns.
- **Watch out for:** an unlimited tree memorizes the training data (overfitting), and small changes in the data can change the tree a lot. A Random Forest fixes this.