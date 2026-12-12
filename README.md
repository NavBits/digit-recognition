# Handwritten Digit Recognition with Neural Networks

Recognises handwritten digits (0–9) from the MNIST dataset using two neural networks:

1. **A multi-layer perceptron written from scratch in NumPy**: forward pass, backpropagation, ReLU, softmax, cross-entropy, dropout and the Adam optimizer are all implemented by hand, with no deep learning library.
2. **A convolutional neural network in PyTorch**: the same problem solved with an industry-standard framework and an architecture designed for images.

Building both shows the maths underneath and how it's done in practice, and lets the two approaches be compared on the same data.

## Results

Test set: the 10,000 MNIST images that were never used for training or model selection.

| Model | Parameters | Epochs | Test accuracy | Test errors |
|---|---|---|---|---|
| NumPy MLP (from scratch) | 235,146 | 15 | **98.25%** | 175 |
| PyTorch CNN | 421,834 | 10 | **99.34%** | 66 |

The CNN makes **62% fewer mistakes** than the MLP.

![Training curves](results/training_curves.png)

![Confusion matrices](results/confusion_matrices.png)

### Findings

- **Overfitting and how dropout fixed it.** The first version of the NumPy MLP had no dropout and a fixed learning rate. Its training loss kept falling while validation loss rose from 0.077 (epoch 4) to 0.109 (epoch 15), a classic sign of memorising the training set. Adding dropout (0.2) and halving the learning rate every 5 epochs raised test accuracy from **97.72% to 98.25%** and kept validation loss flat. Reproduce the old version with `python numpy_mlp.py --dropout 0 --no-lr-decay --experiment`.
- **Why the CNN wins.** The MLP flattens each image into 784 separate numbers, so it has no notion that neighbouring pixels belong together. The CNN's convolution filters slide over the image and detect local strokes and curves wherever they appear. It gets better accuracy even though most of its parameters sit in one dense layer.
- **The mistakes are understandable.** The most common confusions are 9→4 and 5→3 for both models, which are digits that share strokes. Many of the CNN's 66 errors are digits a human would also hesitate over (see `results/cnn_mistakes.png`).
- **Generalising beyond MNIST.** On 10 digits rendered in a typed oblique font (`samples/`), which is a different style from MNIST's handwriting, the CNN got **10/10** right. The MLP got **8/10**, reading the 6 and the 9 as 8s. The CNN's shape-based features transfer better to new styles.

![CNN mistakes](results/cnn_mistakes.png)

## Project structure

```
digit-recognition/
├── data.py              downloads MNIST, loads it, makes the train/validation/test split
├── numpy_mlp.py         neural network from scratch: layers, backprop, dropout, Adam, gradient check
├── pytorch_cnn.py       CNN in PyTorch
├── evaluate.py          compares both models, makes plots and results/summary.json
├── predict.py           predicts the digit in your own image files
├── models/
│   ├── numpy_mlp.npz    trained MLP weights
│   └── pytorch_cnn.pt   trained CNN weights
├── results/             plots, training histories, summary.json
├── samples/             test images for predict.py
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt

python numpy_mlp.py --gradcheck
python numpy_mlp.py
python pytorch_cnn.py
python evaluate.py
python predict.py samples/*.png
```

The trained models are already in `models/`, so `evaluate.py` and `predict.py` work without retraining. MNIST downloads automatically on first run (about 11 MB) into `data/`. On a laptop CPU, the MLP trains in under a minute and the CNN in about 4 minutes.

**On Google Colab:** upload the folder (or push it to GitHub and `git clone` it), then run the same commands with a `!` in front. Set Runtime → Change runtime type → GPU to make the CNN train in seconds; the code picks the GPU up automatically.

**Your own handwriting:** write a digit on paper with a dark pen, photograph it, crop it roughly to the digit, then run:

```bash
python predict.py my_digit.jpg --save-processed
```

`--save-processed` saves the 28×28 image the model actually sees, which is useful if a prediction looks wrong.

## How it works

### Data
MNIST has 60,000 training and 10,000 test images, each 28×28 grayscale. Pixel values are scaled to 0–1. 5,000 training images are held out as a **validation set**, used to pick the best epoch, so the test set stays untouched until the final evaluation.

### NumPy MLP (from scratch)

```
784 inputs → 256 (ReLU, dropout) → 128 (ReLU, dropout) → 10 (softmax)
```

- **Forward pass:** each layer computes `z = a·W + b`, then applies ReLU (`max(0, z)`). The last layer uses softmax to turn 10 scores into probabilities.
- **Loss:** cross-entropy, i.e. `−log(probability given to the correct digit)`.
- **Backpropagation:** the gradient at the output is `probabilities − one_hot(label)`. It is passed backward through each layer with the chain rule: multiply by the transposed weights, then by the ReLU derivative (1 where `z > 0`, else 0), then by the dropout mask.
- **Weight initialisation:** He initialisation, random values scaled by `√(2 / inputs)`, so signals neither explode nor vanish through ReLU layers.
- **Dropout:** during training, each hidden neuron is switched off with 20% probability. The survivors are scaled up by `1/0.8` so the expected output is unchanged (inverted dropout). Dropout is turned off at test time.
- **Adam optimizer:** keeps a running average of each weight's gradient (momentum) and of its squared gradient, giving every weight its own adaptive step size.
- **Gradient check:** `--gradcheck` compares the backprop gradients against numerical ones computed as `(loss(w+ε) − loss(w−ε)) / 2ε`. The relative error is about 3×10⁻⁹, which shows the backprop maths is correct.

### PyTorch CNN

```
Conv 3×3, 32 filters → BatchNorm → ReLU → MaxPool    28×28 → 14×14
Conv 3×3, 64 filters → BatchNorm → ReLU → MaxPool    14×14 → 7×7
Flatten → Dense 128 → ReLU → Dropout 0.3 → Dense 10
```

- **Convolution:** small learnable filters slide across the image to detect edges and strokes, and deeper filters combine these into shapes.
- **Max pooling:** halves the resolution, keeping the strongest response in each 2×2 region. This makes the model tolerant to small shifts.
- **Batch normalisation:** normalises each layer's outputs per batch, which stabilises and speeds up training.
- **Training:** Adam (lr 0.001, halved every 3 epochs), batch size 128. The model with the best validation accuracy is the one saved.

PyTorch computes the gradients automatically (`loss.backward()`). This is the same backpropagation that `numpy_mlp.py` does by hand.

## Ideas to extend

- **Data augmentation:** random small rotations and shifts during training, to make the model robust to messier handwriting.
- **A web app:** a Streamlit page with a drawing canvas (`streamlit-drawable-canvas`) that predicts as you draw.
- **Harder datasets:** EMNIST (letters + digits) or Fashion-MNIST, using the same code with a different loader.
- **Visualise what the CNN learned:** plot the 32 first-layer filters and their activation maps for one digit.
