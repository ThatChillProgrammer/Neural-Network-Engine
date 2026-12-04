# MLEngine

A lightweight, fully connected neural network engine built from scratch in Python using NumPy. This project was created to explore the mathematics and implementation of neural networks without relying on machine learning frameworks such as PyTorch or TensorFlow.

## Features

- Configurable network depth and layer sizes
- Random weight initialization and zero-initialized biases
- Sigmoid activation
- SoftMax activation
- Dynamic forward propagation and backpropagation
- Binary cross-entropy loss
- Full-batch gradient descent
- Configurable learning rate and training epochs
- Single-output and multi-output binary classification
- Predictions on new inputs

## Installation

```bash
pip install numpy
```

## Usage

```python
#==Example Usage==
# Input features: hunger, energy, thirst levels
inputs = [[0,0,0], [1,0,0], [1,1,0], [1,1,1], [0,1,0], [0,0,1]]

# Output labels: eat, sleep, drink
outputs = [[1,1,1], [0,1,1], [0,0,1], [0,0,0], [1,0,1], [1,1,0]]

network = Network([3, 12, 6, 3], inputs, outputs)
network.initializeParameters()
network.setLearningRate(0.1)
network.trainModel(10000)

prediction = network.predict(np.array([[0], [1], [1]]))
softMaxPrediction = network.softmax(prediction)
print(softMaxPrediction)
```

The architecture `[3, 12, 6, 3]` represents three input neurons, two hidden layers with 12 and 6 neurons, and three output neurons. Training observations are supplied as rows; prediction inputs use columns. Predictions are raw sigmoid scores, which can be thresholded for binary classification.

## Future Improvements

- Additional activation and loss functions
- Input normalization and numerical stability
- Model saving and loading
- Mini-batch training and additional optimizers

## Purpose

An educational project focused on understanding neural network internals, matrix operations, and learning algorithms through first-principles implementation.
