import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import json
import os

# =========================
# DATASET SETTINGS
# =========================

# Dataset folder
dataset_path = "dataset"
# Image settings
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# =========================
# DATA PREPROCESSING
# =========================

train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,

    rotation_range=20,
    zoom_range=0.2,
    shear_range=0.2,

    horizontal_flip=True,

    brightness_range=[0.8, 1.2]
)

# Training data
train_data = train_datagen.flow_from_directory(
    dataset_path,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    class_mode='categorical',

    subset='training',

    shuffle=True
)

# Validation data
val_data = train_datagen.flow_from_directory(
    dataset_path,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    class_mode='categorical',

    subset='validation',

    shuffle=False
)

# =========================
# SAVE CLASS NAMES
# =========================

class_names = list(train_data.class_indices.keys())

# Create model folder
os.makedirs("model", exist_ok=True)

# Save class names
with open("model/class_names.json", "w") as f:
    json.dump(class_names, f)

print("\nClass Names:")
print(class_names)

print("\nTotal Classes:", len(class_names))

# =========================
# LOAD PRETRAINED MODEL
# =========================

base_model = MobileNetV2(
    weights='imagenet',

    include_top=False,

    input_shape=(224, 224, 3)
)

# Enable fine tuning
base_model.trainable = True

# =========================
# BUILD MODEL
# =========================

model = models.Sequential([

    base_model,

    layers.GlobalAveragePooling2D(),

    layers.Dense(
        256,
        activation='relu'
    ),

    layers.Dropout(0.5),

    layers.Dense(
        len(class_names),
        activation='softmax'
    )
])

# =========================
# COMPILE MODEL
# =========================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),

    loss='categorical_crossentropy',

    metrics=['accuracy']
)

# =========================
# CALLBACKS
# =========================

# Save best model only
checkpoint = ModelCheckpoint(
    filepath="model/best_model.keras",

    monitor='val_accuracy',

    save_best_only=True,

    mode='max',

    verbose=1
)

# Stop training if no improvement
early_stop = EarlyStopping(
    monitor='val_accuracy',

    patience=5,

    restore_best_weights=True
)

# =========================
# TRAIN MODEL
# =========================

print("\nTraining Started...\n")

history = model.fit(
    train_data,

    validation_data=val_data,

    epochs=30,

    callbacks=[
        checkpoint,
        early_stop
    ]
)

# =========================
# SAVE FINAL MODEL
# =========================

model.save("model/monument_model.keras")

print("\nTraining Complete!")
print("Best model saved successfully!")

# =========================
# FINAL ACCURACY
# =========================

loss, accuracy = model.evaluate(val_data)

print(f"\nValidation Accuracy: {accuracy * 100:.2f}%")