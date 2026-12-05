# Neural Network (`MLPClassifier` / `MLPRegressor`)

**Task:** Supervised classification or regression.

## How it works
A multi-layer perceptron: layers of connected neurons. Each neuron computes a weighted sum of its inputs and applies an activation function. The weights are learned with **backpropagation** and gradient descent, which repeatedly reduces a **loss function** over several passes (epochs) through the training data. The Model page shows the loss curve.

## Preprocessing & scaling
- **Scaling is needed:** unscaled features make training slow or unstable.
- Categories are one-hot encoded and missing values are imputed inside the model pipeline, fitted on the training set only.

## Key hyperparameters in the app
- `hidden_layer_sizes`: number of neurons in each hidden layer.
- `activation`: the function applied by each neuron (for example ReLU or tanh).
- `learning_rate_init`: size of each update step. Too large and the loss jumps around; too small and training is slow.
- `max_iter`: maximum number of epochs. A convergence warning means it should be increased.

## Strengths and pitfalls
- **Strengths:** can learn complex non-linear relationships.
- **Watch out for:** needs more data than simpler models, easy to overfit on small datasets, results vary slightly between runs because of the random start, and the model is hard to interpret. Read the loss curve: if it is still falling at the end, train longer.