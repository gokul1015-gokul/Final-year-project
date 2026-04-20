import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv("../dataset/hmnist_28_28_RGB.csv")

# Separate features and labels
X = data.drop('label', axis=1).values
y = data['label'].values

# Normalize pixel values (0–255 → 0–1)
X = X / 255.0

# Reshape to CNN input format
X = X.reshape(-1, 28, 28, 3)

print("Image data shape:", X.shape)
print("Labels shape:", y.shape)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training samples:", X_train.shape)
print("Testing samples:", X_test.shape)
