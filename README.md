# [MNIST Handwritten Digit Recognition](https://github.com/liukan6/Frontiers_of_Artificial_Intelligence)

**A LeNet-style neural network built from scratch with NumPy.** This project trains a model to recognize handwritten digits from MNIST and implements the forward and backward passes for its core layers without using a deep-learning framework.

> A course project for *Frontiers in Artificial Intelligence* at Zhejiang University.

## At a glance

- **Task:** classify 28 × 28 grayscale images into the ten digit classes (0–9)
- **Model:** two convolution layers, average pooling, and three fully connected layers
- **Implementation:** NumPy operations and manually computed gradients
- **Reported test accuracy:** about **88%** in the saved project results

## How the program works

```text
MNIST image → convolution → sigmoid → average pool
            → convolution → ReLU → average pool
            → fully connected layers → digit prediction
```

The model is trained with mini-batch stochastic gradient descent and cross-entropy loss. During training, the script evaluates test accuracy, saves model parameters, and writes loss and accuracy summaries for TensorBoard.

The main pieces are [`code/train.py`](code/train.py), which defines and trains the model, and [`code/module.py`](code/module.py), which contains the NumPy layers and their backward passes. The implementation includes convolution, max and average pooling, linear layers, ReLU, sigmoid, tanh, softmax, and cross-entropy.

## Results

These plots are from previous runs included with the project. The reported accuracy is a historical result, not a guarantee for a fresh run.

| Training loss | Test accuracy |
|:--:|:--:|
| ![Training loss](image/1.png) | ![Test accuracy](image/2.png) |

### Accuracy by digit

![Class-wise accuracy](image/3.png)

## Explore the repository

- [`code/`](code/) — model, training loop, and layer implementations
- [`MNIST_Dataset/`](MNIST_Dataset/) — MNIST data files used by the program
- [`model&train results/`](model%26train%20results/) — saved checkpoints and experiment outputs
- [LeNet paper](Gradient-based_learning_applied_to_document_recognition.pdf) — *Gradient-Based Learning Applied to Document Recognition* by Yann LeCun and colleagues

## Run it locally

Requires Python 3, NumPy, Matplotlib, tqdm, PyTorch, and TensorBoard. Install dependencies with:

```bash
python -m pip install numpy matplotlib tqdm torch tensorboard
```

Then run from the repository root:

```bash
python code/train.py
```

The script currently points to the MNIST directory using a machine-specific absolute path. Update the two dataset paths in `code/train.py` if you run it from another location. It trains for 10 epochs with batches of 100 and saves `model_epoch_10.npy` in the current directory; if that file exists, training resumes from its parameters. The NumPy implementation uses explicit loops and can take a while to train.
