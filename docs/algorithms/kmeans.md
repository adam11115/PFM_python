# K-Means Clustering

**Task:** Unsupervised learning (clustering) — finds groups in data without a target column.

## How it works
K-Means splits the rows into **K** clusters:
1. Place **K** initial cluster centers (`centroids`).
2. Assign every row to its closest center (Euclidean distance).
3. Move each center to the mean of the rows assigned to it.
4. Repeat steps 2–3 until the centers stop moving or `max_iter` is reached.

## Preprocessing & scaling
- **Scaling is required** because K-Means relies on distances: a column with large numbers (such as salary) would otherwise dominate smaller columns (such as age).
- In this app, the clustering pipeline automatically imputes missing values, one-hot encodes categories, and standardizes features.

## Key hyperparameters in the app
- `n_clusters` (**K**): number of groups to create.
- `init`: how starting centers are placed (`k-means++` spreads them out and is usually best; `random` picks random rows).
- `n_init`: number of independent restarts with different seeds; the run with the lowest inertia is kept.
- `max_iter`: maximum number of iterations per restart.

## Choosing K and evaluating results
- **Elbow curve (Inertia):** inertia is the sum of squared distances to the closest center. It always decreases as K grows; look for the "elbow" where the drop slows down.
- **Silhouette score:** ranges from **-1** to **1** (higher is better). Close to 1 means clusters are compact and well separated.

## Strengths and pitfalls
- **Strengths:** fast, simple, scales well to medium and large tables.
- **Watch out for:** you must choose K; sensitive to outliers; assumes roughly spherical, similar-sized clusters.
