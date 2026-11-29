import os

import numpy as np

from download_data import load_images, load_labels, DATA_DIRECTORY, FILES

# Loading and normalize
train_images = load_images(os.path.join(DATA_DIRECTORY, FILES["train_images"]))
train_labels = load_labels(os.path.join(DATA_DIRECTORY, FILES["train_labels"]))
test_images = load_images(os.path.join(DATA_DIRECTORY, FILES["test_images"]))
test_labels = load_labels(os.path.join(DATA_DIRECTORY, FILES["test_labels"]))


train_images = train_images / 255.0
test_images = test_images / 255.0

learning_rate = 0.1

# FIRST LAYER: 784 inputs -> 128 hidden neurons
# 784 weights, 128 per pixel. Small random values so learning can start unbiased
weight1 = np.random.randn(784, 128) * 0.01
# Shifts the decision threshold. Learned during training
bias1 = np.zeros(128)

# SECOND LAYER: 128 hidden neurons -> 10 outputs
# 128 inputs from hidden layer, 10 outputs for each digit. Small random values so learning can start unbiased
weight2 = np.random.randn(128, 10) * 0.01
# Shifts the decision threshold. Learned during training
bias2 = np.zeros(10)


def softmax(z):
    """Turn 10 raw scores into 10 probabilities that sum to 1"""
    exp_z = np.exp(z - np.max(z))  # subtract max for numerical stability
    return exp_z / exp_z.sum()


def sigmoid(z):
    """Squash any number to 0-1 range, interpretable as probability"""
    return 1 / (1 + np.exp(-z))


def forward(image, w1, b1, w2, b2):
    """Two-layer forward pass: image -> hidden -> prediction"""
    hidden = sigmoid(np.dot(image, w1) + b1)  # 128 numbers
    output = softmax(np.dot(hidden, w2) + b2)  # 10 probabilities
    return hidden, output


def one_hot(label):
    """Converting digit 0-9 into an array of 10 with 1 at the label's position"""
    vec = np.zeros(10)
    vec[label] = 1
    return vec


def compute_loss(output, label):
    """Calculating incorrect network. Penalizes low probability on the correct class"""
    target = one_hot(label)
    return -np.sum(target * np.log(output + 1e-8))


def train_step(image, label, w1, b1, w2, b2):
    # Forward pass
    hidden, output = forward(image, w1, b1, w2, b2)
    loss = compute_loss(output, label)
    target = one_hot(label)

    # Output layer gradients (same idea as before: error = prediction - actual)
    error_output = output - target  # shape: (10,)
    grad_w2 = np.outer(hidden, error_output)  # shape: (128, 10)
    grad_b2 = error_output  # shape: (10,)

    # Hidden layer gradients (chain rule: error flows backward through weights2)
    error_hidden = np.dot(w2, error_output) * hidden * (1 - hidden)  # shape: (128,)
    grad_w1 = np.outer(image, error_hidden)  # shape: (784, 128)
    grad_b1 = error_hidden  # shape: (128,)

    # Update all weights and biases
    w1 = w1 - learning_rate * grad_w1
    b1 = b1 - learning_rate * grad_b1
    w2 = w2 - learning_rate * grad_w2
    b2 = b2 - learning_rate * grad_b2

    return w1, b1, w2, b2, loss


epochs = 10

for epoch in range(epochs):
    total_loss = 0
    for i in range(len(train_images)):
        weight1, bias1, weight2, bias2, loss = train_step(
            train_images[i], train_labels[i], weight1, bias1, weight2, bias2
        )
        total_loss += loss
    avg_loss = total_loss / len(train_images)
    print(f"Epoch {epoch + 1}, Average Loss: {avg_loss:.4f}")

# Test accuracy
correct = 0
for i in range(len(test_images)):
    _, output = forward(test_images[i], weight1, bias1, weight2, bias2)
    predicted_digit = np.argmax(output)
    if predicted_digit == test_labels[i]:
        correct += 1

print(f"Test Accuracy: {correct / len(test_images):.4f}")
