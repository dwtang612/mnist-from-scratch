import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from download_data import DATA_DIRECTORY, FILES, load_images, load_labels

# Load and normalize, same as before
train_images = load_images(os.path.join(DATA_DIRECTORY, FILES["train_images"]))
train_labels = load_labels(os.path.join(DATA_DIRECTORY, FILES["train_labels"]))
test_images = load_images(os.path.join(DATA_DIRECTORY, FILES["test_images"]))
test_labels = load_labels(os.path.join(DATA_DIRECTORY, FILES["test_labels"]))

train_images = train_images / 255.0
test_images = test_images / 255.0

# Convert numpy arrays to PyTorch tensors
train_images = torch.tensor(train_images, dtype=torch.float32)
train_labels = torch.tensor(train_labels, dtype=torch.long)
test_images = torch.tensor(test_images, dtype=torch.float32)
test_labels = torch.tensor(test_labels, dtype=torch.long)

train_dataset = TensorDataset(
    train_images, train_labels
)  # pairs each image with its label
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# print(train_images.shape, train_labels.shape)
model = nn.Sequential(
    nn.Linear(784, 128),  # layer 1: weights1 + bias1
    nn.Sigmoid(),  # hidden activation
    nn.Linear(128, 10),  # layer 2: weights2 + bias2
)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1.0)

epochs = 10

for epoch in range(epochs):
    total_loss = 0
    for images, labels in train_loader:
        output = model(images)
        loss = loss_fn(output, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch + 1}, Average Loss: {avg_loss:.4f}")


with torch.no_grad():
    outputs = model(test_images)
    predicted = outputs.argmax(dim=1)
    accuracy = (predicted == test_labels).float().mean()

print(f"Test Accuracy: {accuracy:.4f}")
