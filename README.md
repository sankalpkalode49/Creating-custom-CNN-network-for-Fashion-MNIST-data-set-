Fashion-MNIST Image Classifier: A CNN Approach 👕👖👟

Welcome to the Fashion-MNIST Image Classifier project! This repository contains a Convolutional Neural Network (CNN) model designed to automatically recognize and categorize images of clothing. Built with PyTorch, this project demonstrates a complete machine learning workflow, from data preparation to model evaluation.

📦 The Fashion-MNIST Dataset
The core of this project is the Fashion-MNIST dataset. It's a fantastic, modern alternative to the classic MNIST dataset, featuring 70,000 grayscale images of fashion items. Each image is a compact 28x28 pixels.

The dataset is divided as follows:

Training Set: 60,000 images used to train the model.

Development Set: 6,000 images used for hyperparameter tuning and monitoring performance during training.

Test Set: 4,000 images reserved for a final, unbiased evaluation of the model's performance.

The 10 distinct categories the model learns to identify are:

T-shirt/top

Trouser

Pullover

Dress

Coat

Sandal

Shirt

Sneaker

Bag

Ankle boot

🧠 The CNN Model Architecture
Our model is a custom-built CNN designed to extract meaningful features from the images. It consists of two main sections: feature extraction layers and a classifier head.

Feature Extraction Layers
Convolutional Block 1: A Conv2d layer with 16 filters, a 3x3 kernel, and padding. The output is passed through a max-pooling layer to downsample the feature maps, followed by Leaky ReLU activation and batch normalization to stabilize training.

Convolutional Block 2: Another Conv2d layer with 32 filters and a 3x3 kernel. This block also uses max-pooling, Leaky ReLU, and batch normalization to learn more complex patterns.

The Classifier
The final feature maps are flattened into a single vector and fed into a series of fully connected (linear) layers. We've included two dropout layers with a 50% probability to prevent the model from overfitting and ensure it generalizes well to new data.

⚙️ Training and Performance
The model is trained for 100 epochs using the Adam optimizer with a learning rate of 0.001. We use Cross-Entropy Loss, a standard choice for multi-class classification problems.

After training, the model's final performance is evaluated on the unseen test set, providing a clear measure of its generalization ability. The training process and results are visualized in the notebook, showing how loss and accuracy evolve over time for both the training and development sets. The final performance on the test set is highlighted on the accuracy plot.

🚀 Getting Started
To run this project, simply open the Fashion_MNIST.ipynb notebook and follow the steps. Make sure you have the necessary libraries installed, including torch, torchvision, and matplotlib.
