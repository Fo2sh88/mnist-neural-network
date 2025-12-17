# Simple MNIST Demo using scikit-learn (TensorFlow requires Python 3.12 or earlier)
# This demonstrates the same neural network concepts with compatible libraries

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report

print("="*60)
print("MNIST-LIKE DIGIT RECOGNITION WITH NEURAL NETWORK")
print("="*60 + "\n")

# STEP 1: LOAD DATA
# load_digits() is similar to MNIST but smaller (8x8 images instead of 28x28)
print("STEP 1: Loading digit dataset...")
digits = load_digits()
x_data = digits.data  # Images (1797 images, 64 features each)
y_data = digits.target  # Labels (0-9)

print(f"  - Total images: {len(x_data)}")
print(f"  - Image size: 8x8 pixels (64 features per image)")
print(f"  - Number of classes: 10 (digits 0-9)\n")

# STEP 2: SPLIT DATA
# 80% for training, 20% for testing
print("STEP 2: Splitting data into training and testing...")
x_train, x_test, y_train, y_test = train_test_split(
    x_data, y_data, 
    test_size=0.2,      # 20% for testing
    random_state=42     # For reproducibility
)

print(f"  - Training images: {len(x_train)}")
print(f"  - Testing images: {len(x_test)}\n")

# STEP 3: NORMALIZE DATA
# Convert pixel values from 0-16 to 0-1 scale
print("STEP 3: Normalizing data (scaling 0-16 to 0-1)...")
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
print("  - Data normalized successfully\n")

# STEP 4: BUILD NEURAL NETWORK
# Create a neural network with 2 hidden layers
print("STEP 4: Building neural network...")
print("  Network structure:")
print("    - Input layer: 64 neurons (one per pixel)")
print("    - Hidden layer 1: 128 neurons, ReLU activation")
print("    - Hidden layer 2: 64 neurons, ReLU activation")
print("    - Output layer: 10 neurons, softmax activation\n")

model = MLPClassifier(
    hidden_layer_sizes=(128, 64),  # Two hidden layers: 128 and 64 neurons
    activation='relu',              # ReLU activation function
    solver='adam',                  # Adam optimizer (same as in TensorFlow example)
    max_iter=1000,                  # Maximum iterations for training
    random_state=42,                # For reproducibility
    verbose=1                       # Show training progress
)

# STEP 5: TRAIN THE MODEL
print("STEP 5: Training the neural network...")
print("  This will take a minute...\n")
model.fit(x_train, y_train)

# STEP 6: EVALUATE ON TEST DATA
print("\n" + "="*60)
print("STEP 6: Evaluating model on test data...")
print("="*60 + "\n")

y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Test Accuracy: {accuracy:.4f}")
print(f"Test Accuracy (%): {accuracy * 100:.2f}%\n")

# STEP 7: MAKE PREDICTIONS
print("="*60)
print("STEP 7: Making predictions on random test images")
print("="*60 + "\n")

# Get 5 random indices
random_indices = np.random.choice(len(x_test), 5, replace=False)

for idx in random_indices:
    # Get prediction for this image
    single_image = x_test[idx].reshape(1, -1)  # Reshape for single prediction
    prediction = model.predict(single_image)[0]
    
    # Get confidence (probability)
    probabilities = model.predict_proba(single_image)[0]
    confidence = np.max(probabilities) * 100
    
    # True label
    true_label = y_test[idx]
    
    # Print results
    print(f"Test Image Index: {idx}")
    print(f"  True digit: {true_label}")
    print(f"  Predicted: {prediction}")
    print(f"  Confidence: {confidence:.2f}%")
    if prediction == true_label:
        print(f"  Result: CORRECT ✓")
    else:
        print(f"  Result: WRONG ✗")
    print()

# STEP 8: DETAILED CLASSIFICATION REPORT
print("="*60)
print("STEP 8: Detailed Classification Report")
print("="*60 + "\n")

print(classification_report(y_test, y_pred, 
      target_names=[str(i) for i in range(10)]))

print("="*60)
print("Training complete! Neural network is working!")
print("="*60)
