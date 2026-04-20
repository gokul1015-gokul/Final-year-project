import numpy as np
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("../model/skin_disease_cnn_model.h5")

# Class labels (HAM10000)
class_names = [
    "Actinic keratoses (akiec)",
    "Basal cell carcinoma (bcc)",
    "Benign keratosis-like lesions (bkl)",
    "Dermatofibroma (df)",
    "Melanocytic nevi (nv)",
    "Vascular lesions (vasc)",
    "Melanoma (mel)"
]

# Load image
image_path = "../test_images/sample.jpg"
img = cv2.imread(image_path)

if img is None:
    raise ValueError("Image not found. Check file name and path.")

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Resize, normalize, reshape
img_resized = cv2.resize(img, (28, 28))
img_normalized = img_resized / 255.0
img_input = img_normalized.reshape(1, 28, 28, 3)

# Predict
pred = model.predict(img_input)
predicted_class = np.argmax(pred)
confidence = np.max(pred) * 100

# Show result
plt.imshow(img)
plt.axis("off")
plt.title(f"Prediction: {class_names[predicted_class]}\nConfidence: {confidence:.2f}%")
plt.show()

print("Predicted Disease:", class_names[predicted_class])
print("Confidence:", confidence)