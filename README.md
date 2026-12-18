# Kaggle: MNIST Digit Recognizer

A notebook for Kaggle's [Digit Recognizer](https://www.kaggle.com/c/digit-recognizer) competition. It runs a series of controlled experiments to choose a CNN architecture for classifying handwritten digits from MNIST.

![Python](https://img.shields.io/badge/Python-3-blue)
![Keras](https://img.shields.io/badge/Keras-CNN-D00000)
![Kaggle](https://img.shields.io/badge/Kaggle-Digit%20Recognizer-20BEFF)

## Approach

The images are scaled to the range 0–1 and reshaped to `28×28×1`. The labels are one-hot encoded, and a third of the training data is held back for validation. Every model is trained with Adam and an annealed learning rate (`1e-3 × 0.95^epoch`). The experiments then change one design choice at a time:

| Experiment | Question | Variants compared |
|---|---|---|
| 1 | How many convolution and subsampling pairs? | 1, 2 or 3 pairs of `Conv2D(5×5)` + `MaxPool2D` |
| 2 | How many feature maps? | 6 networks with 8→16 up to 48→96 filters |
| 3 | How large should the dense layer be? | 8 networks with 0, 32, 64 … 2048 neurons |
| 4 | How much dropout? | 8 networks with dropout rates from 0.0 to 0.7 |

Each experiment plots validation accuracy against the epoch for every variant. The conclusion of Experiment 1 is that 3 pairs are only slightly better than 2, which isn't worth the extra computation, so the later experiments use 2 pairs.

The final model then predicts `test.csv` and writes the submission to `MNIST-CNN.csv`.

## Files

| File | Contents |
|---|---|
| `MNSIT.ipynb` | The notebook |
| `MNSIT/MNSIT.ipynb` | An identical copy of the notebook |
| `MNSIT/Code` | Empty placeholder file |

## Running it

**On Kaggle (easiest):** create a notebook in the Digit Recognizer competition and upload `MNSIT.ipynb`. The paths `../input/train.csv` and `../input/test.csv` already point to the competition data there.

**Locally:** download `train.csv` and `test.csv` from the competition, put them in a folder called `input/` next to this repository's folder, then run:

```bash
pip install tensorflow keras pandas numpy scikit-learn matplotlib
jupyter notebook MNSIT.ipynb
```

> The notebook uses standalone Keras 2.x with the `acc`/`val_acc` history keys. With TensorFlow 2.x, import from `tensorflow.keras` and use `accuracy`/`val_accuracy` instead.

## Expected result

A well-tuned CNN of this kind usually reaches **about 99.5% accuracy** on the Kaggle leaderboard. The notebook in this repository was saved without outputs, so it doesn't contain a recorded score.
