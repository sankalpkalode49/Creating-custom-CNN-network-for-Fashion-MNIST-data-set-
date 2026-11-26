# Fashion-MNIST Image Classifier: A CNN Approach 👕👖👟

This project trains a Convolutional Neural Network (CNN) in PyTorch to recognise clothing items in images. It covers the whole workflow, from loading and augmenting the data to training, model selection and a final test evaluation.

## 📦 The Fashion-MNIST dataset

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) is a modern alternative to the classic MNIST digits. It has 70,000 grayscale images of fashion items, 28×28 pixels each.

| Split | Images | Used for |
|---|---|---|
| Training | 60,000 | Training the model, with random horizontal flips as augmentation |
| Development | 6,000 | Choosing the best epoch and watching for overfitting |
| Test | 4,000 | A final, unbiased evaluation |

The development and test sets are a random split of the official 10,000-image test set. They aren't augmented, so the evaluation reflects real images. A fixed random seed keeps the split and the results reproducible.

The 10 classes are: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag and Ankle boot.

## 🧠 Model architecture

**Feature extraction**

- **Block 1:** Conv2d (16 filters, 3×3, padding 1) → max-pool 2×2 → batch norm → Leaky ReLU. Output 16×14×14.
- **Block 2:** Conv2d (32 filters, 3×3) → max-pool 2×2 → batch norm → Leaky ReLU. Output 32×6×6.

**Classifier**

Flatten (1152) → Linear 64 → Leaky ReLU → Dropout 0.5 → Linear 32 → Leaky ReLU → Dropout 0.5 → Linear 10.

## ⚙️ Training and evaluation

- Adam optimiser, learning rate 0.001, cross-entropy loss, batch size 32, 100 epochs.
- After every epoch the model is scored on the development set. The weights from the best epoch are kept, so the final model isn't simply the last, possibly overfitted, one.
- The best model is then scored once on the test set.
- The notebook plots loss and accuracy for the training and development sets, with the test result marked at the chosen epoch.

## 🚀 Getting started

```bash
pip install -r requirements.txt
jupyter notebook Fashion_MNIST.ipynb
```

Run the cells in order. The dataset downloads itself to `./data` on the first run. A GPU is used if one is available; training on a CPU works but is much slower.
