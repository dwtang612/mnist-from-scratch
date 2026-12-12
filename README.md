# MNIST from Scratch

A handwritten digit classifier built three ways: a single neuron, a two-layer network written by hand in NumPy, and the same network rebuilt in PyTorch. The goal was to understand what a neural network actually does before letting a framework do it for me.

![Sample MNIST digits](digits.png)

## Results

| Version | What it does | Test accuracy |
|---|---|---|
| `network.py` | Single neuron, NumPy. Answers "is this a 5?" | 95.3% |
| `full_network.py` | Two-layer network (784 → 128 → 10), NumPy, one image at a time | 97.4% |
| `pytorch_network.py` | Same network in PyTorch, mini-batches of 64, learning rate 1.0 | 97.7% |

The NumPy and PyTorch versions land within a fraction of a percent of each other, which confirms the hand-written backpropagation computes the same gradients as PyTorch's autograd.

## How to run

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                  # install dependencies
uv run python download_data.py           # download MNIST into data/
uv run python visualize.py               # show a grid of sample digits
uv run python network.py                 # train the single neuron
uv run python full_network.py            # train the NumPy network
uv run python pytorch_network.py         # train the PyTorch network
```

## Files

- `download_data.py`: downloads the four MNIST files and parses their binary format (big-endian headers, raw pixel bytes) into NumPy arrays
- `visualize.py`: reshapes the flat 784-pixel vectors back into 28x28 images and plots them
- `network.py`: one neuron with sigmoid activation, binary cross-entropy loss, and gradient descent
- `full_network.py`: 128-neuron hidden layer, softmax output, cross-entropy loss, and backpropagation through both layers, all in NumPy
- `pytorch_network.py`: the same architecture using `nn.Linear`, `CrossEntropyLoss`, autograd, and a `DataLoader`

## What I learned

- **Backpropagation is the chain rule.** Writing the gradients for each layer by hand made `loss.backward()` stop being magic.
- **Accuracy can mislead.** About 90% of MNIST digits aren't 5s, so a model that always says "not a 5" scores 90% while learning nothing. My single neuron's 95% is only meaningful compared with that baseline.
- **Vectorize, don't loop.** NumPy and PyTorch operations on whole arrays replace Python loops and run far faster.
- **Batching is a trade-off.** Mini-batches of 64 made training much faster but cut the number of weight updates per epoch from 60,000 to 938. At the same learning rate, accuracy dropped to 94.4%. Raising the learning rate from 0.1 to 1.0 brought it back up to 97.7%.
- **PyTorch accumulates gradients.** Forgetting `optimizer.zero_grad()` silently breaks training.