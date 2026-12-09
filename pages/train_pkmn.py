import json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0

# Paths & hyperparameters
PREPARED_DIR = Path("../pkmn/prepared")
SPLITS_CSV = PREPARED_DIR / "splits.csv"
LABELS_JSON = PREPARED_DIR / "labels.json"
ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 32
WARMUP_EPOCHS = 8
FINETUNE_EPOCHS = 12
FINE_TUNE_AT = -30  # Unfreeze last 30 layers of EfficientNetB0 (excluding BN)
SEED = 42

tf.keras.utils.set_random_seed(SEED)

# Optional: enable memory growth on local GPU (e.g. RTX 3060)
for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

df = pd.read_csv(SPLITS_CSV)
with LABELS_JSON.open("r", encoding="utf-8") as f:
    label_meta = json.load(f)

num_classes = len(label_meta["idx_to_label"])
idx_to_label = {int(k): v for k, v in label_meta["idx_to_label"].items()}

train_df = df[df["split"] == "train"].reset_index(drop=True)
val_df = df[df["split"] == "val"].reset_index(drop=True)
test_df = df[df["split"] == "test"].reset_index(drop=True)

data_augmentation = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.10),
        layers.RandomContrast(0.10),
    ],
    name="augmentation",
)


def decode_and_resize(path: tf.Tensor, label: tf.Tensor):
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE], method="bilinear")
    img = tf.cast(img, tf.float32)  # Keep [0, 255] for EfficientNetB0 internal rescaling
    return img, tf.one_hot(label, depth=num_classes)


def make_dataset(sub_df: pd.DataFrame, training: bool = False) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((sub_df["path"].values, sub_df["label_idx"].values))
    if training:
        ds = ds.shuffle(buffer_size=len(sub_df), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.map(
            lambda x, y: (data_augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


train_ds = make_dataset(train_df, training=True)
val_ds = make_dataset(val_df, training=False)
test_ds = make_dataset(test_df, training=False)


def build_model() -> keras.Model:
    base_model = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base_model.trainable = False

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="pkmn_efficientnet_b0")


model = build_model()
base_model = model.get_layer("efficientnetb0")

metrics = [
    keras.metrics.CategoricalAccuracy(name="acc"),
    keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc"),
]

# Stage 1: Train classification head with frozen backbone
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=metrics,
)

checkpoint_cb = keras.callbacks.ModelCheckpoint(
    filepath=str(ARTIFACTS_DIR / "best_model.keras"),
    monitor="val_acc",
    mode="max",
    save_best_only=True,
    verbose=1,
)
early_stop_cb = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1,
)

hist_stage1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=WARMUP_EPOCHS,
    callbacks=[checkpoint_cb, early_stop_cb],
)

# Stage 2: Fine-tune top backbone layers (keep BatchNorm frozen)
base_model.trainable = True
for layer in base_model.layers[:FINE_TUNE_AT]:
    layer.trainable = False
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=5e-5),
    loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=metrics,
)

hist_stage2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=WARMUP_EPOCHS + FINETUNE_EPOCHS,
    initial_epoch=len(hist_stage1.history["loss"]),
    callbacks=[checkpoint_cb, early_stop_cb],
)

# Load best checkpoint for final test evaluation
best_model = keras.models.load_model(ARTIFACTS_DIR / "best_model.keras")
test_loss, test_acc, test_top3 = best_model.evaluate(test_ds, verbose=0)
print(f"\nTest Loss: {test_loss:.4f} | Test Top-1 Acc: {test_acc:.4f} | Test Top-3 Acc: {test_top3:.4f}")

# Gather per-sample predictions on test set for confusion / error summary
probs = best_model.predict(test_ds, verbose=0)
pred_indices = np.argmax(probs, axis=1)
true_indices = test_df["label_idx"].to_numpy()

confused_pairs = {}
for t_idx, p_idx in zip(true_indices, pred_indices):
    if t_idx != p_idx:
        pair_key = f"{idx_to_label[int(t_idx)]} -> {idx_to_label[int(p_idx)]}"
        confused_pairs[pair_key] = confused_pairs.get(pair_key, 0) + 1

top_confusions = sorted(confused_pairs.items(), key=lambda item: item[1], reverse=True)[:15]

combined_history = {}
for h in (hist_stage1.history, hist_stage2.history):
    for k, v in h.items():
        combined_history.setdefault(k, []).extend([float(x) for x in v])

with (ARTIFACTS_DIR / "history.json").open("w", encoding="utf-8") as f:
    json.dump(combined_history, f, indent=2)

with (ARTIFACTS_DIR / "test_metrics.json").open("w", encoding="utf-8") as f:
    json.dump(
        {
            "test_loss": float(test_loss),
            "test_top1_acc": float(test_acc),
            "test_top3_acc": float(test_top3),
            "top_confusions": [{"pair": k, "count": v} for k, v in top_confusions],
        },
        f,
        indent=2,
    )

print("Saved best_model.keras, history.json, and test_metrics.json to artifacts/")