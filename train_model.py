import os
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import (
    MobileNetV2, ResNet50, VGG16, InceptionV3, EfficientNetB0
)
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess
from tensorflow.keras.applications.inception_v3 import preprocess_input as inception_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.metrics import classification_report, confusion_matrix

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# ==== SETTINGS ====
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8
EPOCHS = 12
DATA_DIR = "dataset_done"
MODEL_NAME = "MobileNetV2"  # Ganti sesuai model yang mau diuji

# ==== FUNGSI PILIH MODEL ====
def get_model_and_preprocess(name):
    if name == "MobileNetV2":
        return MobileNetV2(weights="imagenet", include_top=False, input_shape=(224,224,3)), mobilenet_preprocess
    elif name == "ResNet50":
        return ResNet50(weights="imagenet", include_top=False, input_shape=(224,224,3)), resnet_preprocess
    elif name == "VGG16":
        return VGG16(weights="imagenet", include_top=False, input_shape=(224,224,3)), vgg_preprocess
    elif name == "InceptionV3":
        return InceptionV3(weights="imagenet", include_top=False, input_shape=(224,224,3)), inception_preprocess
    elif name == "EfficientNetB0":
        return EfficientNetB0(weights="imagenet", include_top=False, input_shape=(224,224,3)), efficientnet_preprocess
    else:
        raise ValueError("Model tidak dikenali")

# ==== BASE MODEL ====
base_model, preprocess_input = get_model_and_preprocess(MODEL_NAME)
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False

# ==== BUILD MODEL ====
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
predictions = Dense(4, activation="softmax")(x)
model = Model(inputs=base_model.input, outputs=predictions)

# ==== DATA GENERATOR ====
train_datagen = ImageDataGenerator(preprocessing_function=preprocess_input,
                                   rotation_range=20,
                                   zoom_range=0.2,
                                   horizontal_flip=True)
val_test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_generator = train_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "train"),
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)
val_generator = val_test_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "val"),
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)
test_generator = val_test_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "test"),
    target_size=IMAGE_SIZE,
    batch_size=1,
    class_mode="categorical",
    shuffle=False
)

# ==== COMPILE ====
model.compile(optimizer=Adam(learning_rate=1e-4),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

# ==== CALLBACKS ====
callbacks = [
    ModelCheckpoint(filepath=f"best_{MODEL_NAME}.h5",
                    monitor="val_accuracy",
                    save_best_only=True,
                    verbose=1),
    EarlyStopping(monitor="val_loss",
                  patience=3,
                  restore_best_weights=True,
                  verbose=1)
]

# ==== TRAINING ====
history = model.fit(train_generator,
                    validation_data=val_generator,
                    epochs=EPOCHS,
                    callbacks=callbacks)

# ==== EVALUASI ====
print("\nEvaluasi di data test:")
loss, acc = model.evaluate(test_generator)
print(f"Akurasi Test: {acc*100:.2f}%")

# ==== PREDIKSI & METRIK ====
predictions = model.predict(test_generator)
y_pred = np.argmax(predictions, axis=1)
y_true = test_generator.classes
labels = list(test_generator.class_indices.keys())

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=labels, zero_division=0))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_true, y_pred)
print(cm)

# ==== VISUALISASI CONFUSION MATRIX ====
cm_df = pd.DataFrame(cm, index=labels, columns=labels)
plt.figure(figsize=(6, 5))
sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues")
plt.title(f"Confusion Matrix - {MODEL_NAME}")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.show()

# ==== VISUALISASI TRAINING ====
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Train Acc")
plt.plot(history.history["val_accuracy"], label="Val Acc")
plt.title(f"Accuracy - {MODEL_NAME}")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.title(f"Loss - {MODEL_NAME}")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()
