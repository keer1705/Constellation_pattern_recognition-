import tensorflow as tf
from tensorflow.keras import models
from tensorflow.keras import layers
import os
import matplotlib.pyplot as plt 

def build_cnn_model():
    print("Building CNN model...")
    model = models.Sequential([
        layers.Input(shape=(180, 180, 3)),
        layers.Rescaling(1./255),
       
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Flatten(),

        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),

        layers.Dense(1, activation='sigmoid')
    ])
    return model

def load_and_prepare_data():
    print("Loading and preparing data...")
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        "datasets/train",
        label_mode='binary',
        image_size=(180, 180),
        batch_size=32,
        shuffle=True).cache().prefetch(buffer_size=tf.data.AUTOTUNE)
   
    val_dataset = tf.keras.utils.image_dataset_from_directory(
        "datasets/val",
          label_mode='binary',
          image_size=(180, 180),
          batch_size=32,
          shuffle=False).cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    print("Data loading complete!")
    return train_dataset, val_dataset


def train_model(model, train_dataset, val_dataset):
    print("Starting model training...")
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
   
    callbacks = [
        # Early stopping is a technique used in machine learning to prevent a model from overfitting by stopping
        #  the training processwhen its performance on a validation dataset begins to degrade after a period of improvement
        tf.keras.callbacks.EarlyStopping(monitor='val_loss',
                                patience=5,
                                restore_best_weights=True),
        # ReduceLROnPlateau is a learning rate scheduler that lowers the learning rate when a monitored metric stops improving 
        # for a set number of epochs. This helps the model escape local minima and converge better by taking smaller steps in later training.
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',
                                factor=0.5,
                                patience=3,
                                min_lr=0.0001)
    ]
   
    print("Training progress:")
    history = model.fit(train_dataset,
                         validation_data=val_dataset,
                         epochs=20, callbacks=callbacks,
                         verbose=1)
    print("Training complete!")
    return history

def analyze_training_results(history):
    print(" Analyzing training results")
    acc, val_acc, loss, val_loss = history.history['accuracy'], history.history['val_accuracy'], history.history['loss'], history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(15, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.title('Accuracy Over Time')

    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.title('Loss Over Time')
    plt.legend()
    plt.show()

def predict_constellation(model, image_path):
    print(f"Analyzing image: {image_path}")
    
    if not os.path.exists(image_path):
        print("Image does not exist.")
        return
        
    try:
        img = tf.keras.utils.load_img(image_path, target_size=(180, 180))
        img_array = tf.expand_dims(tf.keras.utils.img_to_array(img), 0)
        
        predictions = model.predict(img_array, verbose=0)
        score = predictions[0][0]

        result = "Constellation Possible" if score > 0.65 else "No Constellation"
        confidence = score if score > 0.5 else 1 - score

        print(f"\nRESULT: {result}")
        # print(f"Confidence: {confidence:.2f} ({confidence*100:.0f}%)")
    
    except Exception as e:
        print(f"error processing image: {e}")

model_path = 'constellation_detector.h5'

if not os.path.exists(model_path):
    print(f"Error: Model file '{model_path}' not found.")
    print("train the model first !")
print("Loading pre-trained model...")
model = models.load_model(model_path)
    
while True:
    user_image_path = input("\nEnter the path: ")
    if user_image_path.lower() == 'q':
        break
    predict_constellation(model, user_image_path)

