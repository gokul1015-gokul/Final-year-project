import pandas as pd

# Load dataset
data = pd.read_csv("../dataset/hmnist_28_28_RGB.csv")

# Display basic info
print("Dataset shape:", data.shape)
print("\nFirst 5 rows:")
print(data.head())

# Check label distribution
print("\nClass distribution:")
print(data['label'].value_counts())