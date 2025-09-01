import tensorflow as tf
from tensorflow.keras import models, layers
import os
import numpy as np
from PIL import Image

def predict_constellation(model, image_path):
    print(f"Analyzing image: {image_path}")
    if not os.path.exists(image_path):
        print("Error: The specified image file does not exist.")
        return
    
    try:
        img = tf.keras.utils.load_img(image_path, target_size=(180, 180))
        img_array = tf.expand_dims(tf.keras.utils.img_to_array(img), 0)
        predictions = model.predict(img_array, verbose=0)
        score = predictions[0][0]
        result = "CONSTELLATION DETECTED" if score > 0.65 else "NO CONSTELLATION"
        confidence = score if score > 0.65 else 1 - score
        print(f"\nRESULT: {result}")
        print(f"Confidence: {confidence:.2f} ({confidence*100:.0f}%)")
    except Exception as e:
        print(f"An error occurred while processing the image: {e}")

def main():
    model_path = 'constellation_detector.h5'
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found.")
        print("Please train the model first by running the full script.")
        return

    print("Loading pre-trained model...")
    model = models.load_model(model_path)
    
    while True:
        user_image_path = input("\nEnter the path to the image you want to analyze (or 'q' to quit): ")
        if user_image_path.lower() == 'q':
            break
        predict_constellation(model, user_image_path)

if __name__ == "__main__":
    main()