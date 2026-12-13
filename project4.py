# PROJECT 4: IMAGE RECOGNITION USING AI
# DecodeLabs Artificial Intelligence Internship

# 1. Import Libraries
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)
from tensorflow.keras.preprocessing import image

import os

# 2. Load Pre-trained AI Model
print("Loading AI Model...")

model = MobileNetV2(weights="imagenet")

print("AI Model Loaded Successfully!")

# 3. Load Sample Image
image_path = "sample.jpg"

if not os.path.exists(image_path):
    print("ERROR: sample.jpg not found!")
    print("Please put sample.jpg in the project folder.")
    raise SystemExit

img = image.load_img(image_path, target_size=(224, 224))

# 4. Convert Image into Array
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)

# 5. Preprocess Image
img_array = preprocess_input(img_array)

print("\nImage Processing Completed!")

# 6. Perform AI Prediction
predictions = model.predict(img_array, verbose=0)

# 7. Decode Prediction Results
results = decode_predictions(predictions, top=5)[0]

print("\n========== IMAGE RECOGNITION RESULTS ==========")

for i, result in enumerate(results, start=1):
    label = result[1]
    confidence = result[2] * 100

    print(f"{i}. {label}: {confidence:.2f}%")

# 8. Display Main Prediction
main_prediction = results[0][1]
main_confidence = results[0][2] * 100

print("\n==============================================")
print("FINAL RESULT")
print("Recognized Object:", main_prediction)
print(f"Confidence: {main_confidence:.2f}%")
print("PROJECT 4 COMPLETED SUCCESSFULLY!")

# 9. Display Image and Prediction
plt.figure(figsize=(8, 6))
plt.imshow(img)
plt.title(
    f"Recognized: {main_prediction}\n"
    f"Confidence: {main_confidence:.2f}%"
)
plt.axis("off")
plt.tight_layout()
plt.savefig("recognition_result.png")
plt.show()