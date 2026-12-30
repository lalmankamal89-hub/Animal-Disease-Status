"""Train an animal-condition image classifier using labeled folders.

Required structure:
dataset/train/<class_name>/*.jpg
dataset/validation/<class_name>/*.jpg

The class folder names become the output labels.
"""
import json
from pathlib import Path
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "dataset" / "train"
VAL_DIR = ROOT / "dataset" / "validation"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10
SEED = 42

for folder in (TRAIN_DIR, VAL_DIR):
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing folder: {folder}")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
    label_mode="int", shuffle=True, seed=SEED
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
    label_mode="int", shuffle=False
)
class_names = train_ds.class_names
if len(class_names) < 2:
    raise ValueError("At least two class folders are required in dataset/train.")
if val_ds.class_names != class_names:
    raise ValueError(
        "Train and validation class folders differ. Create the same class folders in both."
    )
for name in class_names:
    train_count = sum(1 for p in (TRAIN_DIR / name).iterdir() if p.is_file())
    val_count = sum(1 for p in (VAL_DIR / name).iterdir() if p.is_file())
    if train_count == 0 or val_count == 0:
        raise ValueError(f"Class '{name}' needs images in both train and validation folders.")

with (MODEL_DIR / "class_names.json").open("w", encoding="utf-8") as f:
    json.dump(class_names, f, indent=2)

autotune = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(autotune)
val_ds = val_ds.prefetch(autotune)

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
], name="augmentation")

backbone = tf.keras.applications.MobileNetV2(
    input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet"
)
backbone.trainable = False

inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
x = augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = backbone(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_DIR / "best_model.keras", monitor="val_loss", save_best_only=True
    )
]
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)
model.save(MODEL_DIR / "animal_disease_model.keras")

loss, accuracy = model.evaluate(val_ds, verbose=0)
print(f"Validation loss: {loss:.4f}")
print(f"Validation accuracy: {accuracy:.4f}")
print(f"Model saved: {MODEL_DIR / 'animal_disease_model.keras'}")
print(f"Labels saved: {MODEL_DIR / 'class_names.json'}")
print("Evaluate on a separate test set before any real-world use.")
