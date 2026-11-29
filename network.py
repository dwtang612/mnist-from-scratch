import os

import numpy as np

from download_data import load_images, load_labels, DATA_DIRECTORY, FILES

train_images = load_images(os.path.join(DATA_DIRECTORY, FILES["train_images"]))
train_labels = load_labels(os.path.join(DATA_DIRECTORY, FILES["train_labels"]))

train_images = train_images / 255.0
train_labels = train_labels == 5
learning_rate = 0.1

# 784 weights, one per pixel. Small random values so learning can start unbiased
weight_value = np.random.randn(784) * 0.01
# Shifts the decision threshold. Learned during training
bias = 0.0


def sigmoid(z):
    """Squash any number to 0-1 range, interpretable as probability"""
    return 1 / (1 + np.exp(-z))


def forward(image, weights, bias):
    """One pass through the neuron: weighted sum + bias, then sigmoid"""
    z = np.dot(image, weights) + bias
    return sigmoid(z)


def compute_loss(prediction, actual):
    """Measures how wrong the neuron is. High loss = confident and wrong"""
    return -(actual * np.log(prediction) + (1 - actual) * np.log(1 - prediction))


def train_step(image, actual, weights, bias):
    prediction = forward(image, weights, bias)
    loss = compute_loss(prediction, actual)
    error = prediction - actual
    weight_gradients = error * image
    bias_gradient = error

    weights = weights - learning_rate * weight_gradients
    bias = bias - learning_rate * bias_gradient
    return weights, bias, loss


# print(f"Prediction: {prediction}, Actual: {train_labels[0]}")
# print(f"Loss: {loss}")

epochs = 10

for epoch in range(epochs):
    total_loss = 0
    for i in range(len(train_images)):
        weight_value, bias, loss = train_step(
            train_images[i], train_labels[i], weight_value, bias
        )
        total_loss += loss
    avg_loss = total_loss / len(train_images)
    print(f"Epoch {epoch + 1}, Average Loss: {avg_loss:.4f}")


test_images = load_images(os.path.join(DATA_DIRECTORY, FILES["test_images"]))
test_labels = load_labels(os.path.join(DATA_DIRECTORY, FILES["test_labels"]))
test_images = test_images / 255.0
test_labels = test_labels == 5

correct = 0
for i in range(len(test_images)):
    prediction = forward(test_images[i], weight_value, bias)
    predicted_label = prediction > 0.5
    if predicted_label == test_labels[i]:
        correct += 1

accuracy = correct / len(test_images)
print(f"Test Accuracy: {accuracy:.4f}")
