import tensorflow as tf
from tensorflow.keras import layers,models
import numpy as np
import os
import matplotlib.pyplot as plt

img_height,img_width=180,180
batch_size=32
epochs=15

base_dir="dataset"
train_dir=os.path.join(base_dir,"train")
val_dir=os.path.join(base_dir,"val")

print("loading and preparing datasets")

# loading images and their labels 

train_dataset=tf.keras.utils.image_dataset_from_directory(
    train_dir,
    label_mode='binary',
    image_size=(img_height,img_width),
    batch_size=batch_size,
    shuffle=True
)

val_dataset=tf.keras.utils.image_dataset_from_directory(
    train_dir,
    label_mode='binary',
    image_size=(img_height,img_width),
    batch_size=batch_size,
)

# normalizing pixel values to be between 0 and 1
# Before: pixel values [0, 128, 255]
# After:  pixel values [0, 0.502, 1.0]
normlalization_layer=layers.Rescaling(1./255)

# to apply normalization to every image in the training dataset
# x : image , y: label
# Memory efficient - transforms during training, not stored
normalized_train_ds=train_dataset.map(lambda x,y:(normlalization_layer(x),y))
#  to Same normalization for validation dataset.
normalized_val_ds=val_dataset.map(lambda x,y:(normlalization_layer(x),y))

# AUTOTUNE means: "Don’t make me guess. TensorFlow, you figure out the best number automatically!"
AUTOTUNE=tf.data.AUTOTUNE
normalized_train_ds=normalized_train_ds.cache().prefetch(buffer_size=AUTOTUNE)
normalized_cal_ds=normalized_val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# preparing CNN model
print("...preparing CNN model...")

model=models.Sequential([
    # 1st con2d layer
    layers.Conv2D(32,(3,3),activation='relu',input_shape=(img_height,img_width,3)),
    # maxpooling2d layer
    layers.MaxPooling2D(pool_size=(2,2)),

    # 2nd conv2d layer
    layers.Conv2D(64,(3,3),activation='relu'),
    layers.MaxPooling2D(pool_size=(2,2)),

    # 3rd conv2d layer
    layers.Conv2D(128,(3,3),activation='relu'),
    layers.MaxPooling2D((2,2)),

    # flattern layer 3d --> 1d
    layers.Flattern(),

    # dense layer 
    layers.Dense(128,activation='relu'),

    # output layer
    layers.Dense(1,activation='sigmoid')
])


# display model architecture
model.summary()
print("...compiling model...")

model.complie(optimized='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

print("training model....")

history=model.fit(
    normalized_train_ds,
    val_dataset=normalized_val_ds,
    epochs=epochs
)

# saving trained model
model.save('constellation_classification.h5')
print("model is completely saved successfully!!!")

# ploting training history

def plot_history(history):
    acc=history.history['accuracy']
    val_acc=history.history['val_accuracy']
    loss=history.history['loss']
    val_loss=history.history['val_loss']
    epochs_range=range(epochs)

    plt.figure(figsize=(12,6))
    plt.subplot(1,2,1)
    plt.plot(epochs_range,acc,label='Training Accuracy')
    plt.plot(epochs_range,val_acc,label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and validation Accuracy')

    plt.subplot(1,2,2)
    plt.plot(epochs_range,loss,label='Training Loss')
    plt.plot(epochs_range,val_loss,label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and validation Loss')
    plt.show()

plt.history(history)

# predictiing on new input image

def predict_image(model,image_path):
    img=tf.keras.utils.load_img(image_path,target_size=(img_height,img_width))
    img_array=tf.keras.utils.img_to_array(img)
    # adding a batch dimension
    img_array=tf.expand_dims(img_array,0)

    # predict the class
    predictions=model.predict(img_array)
    score=predictions[0][0]

    if score>0.5:
        print(f"Predcition: Constellation (score:{score:.2f})")
    else:
        print(f"Predcition: No Constellation (score:{score:.2f})")


# Example usage of the prediction function
print("\n--- Testing the model on a new image ---")
# Replace 'path/to/your/test_image.jpg' with a real image path
test_image_path = 'testing_w_const.jpg'

if os.path.exists(test_image_path):
    predict_image(model, test_image_path)
else:
    print(f"Error: The test image file at '{test_image_path}' does not exist. Please provide a valid path.")
