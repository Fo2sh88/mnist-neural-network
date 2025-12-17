# MNIST Digit Recognition with Deep Learning

A simple Python deep learning project to recognize handwritten digits (0-9) using a neural network.

## What is MNIST?
MNIST is a dataset of 70,000 handwritten digit images (28x28 pixels). The task is to train a neural network to correctly identify which digit (0-9) is in each image.

## Features
- Load and preprocess MNIST dataset
- Build a neural network with Keras/TensorFlow
- Train the model on digit images
- Evaluate accuracy on test data
- Make predictions on new images

## Project Structure
```
mnist-digit-recognition/
├── model.py          # Main neural network model and training code
├── requirements.txt  # Python dependencies
└── README.md        # This file
```

## Requirements
- Python 3.7+
- TensorFlow 2.x (includes Keras)
- NumPy
- Matplotlib (for visualization)

## Installation
```bash
pip install -r requirements.txt
```

## How to Run
```bash
python model.py
```

## What You'll Learn
- How neural networks work
- Loading and preprocessing data
- Building a model with Keras
- Training and evaluating models
- Making predictions
