# Yaduraj Singh | Roll No: 245UAI130
import json

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from common import (
    MODELS_DIR,
    PLOTS_DIR,
    build_feature_frame,
    build_preprocessor,
    clean_dataset,
    compute_metrics,
    ensure_directories,
    load_dataset,
    save_metrics,
    save_preprocessor,
    split_data,
)


def build_model(input_dim: int) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def plot_loss(history: tf.keras.callbacks.History) -> None:
    plt.figure(figsize=(8, 6))
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Keras Training Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "keras_loss_curve.png")
    plt.close()


def plot_predictions(y_test, predictions) -> None:
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, predictions, alpha=0.6)
    plt.xlabel("Actual Selling Price")
    plt.ylabel("Predicted Selling Price")
    plt.title("Keras Model: Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "keras_actual_vs_predicted.png")
    plt.close()


def main() -> dict[str, float]:
    ensure_directories()
    df = clean_dataset(load_dataset())
    x, y = build_feature_frame(df)
    x_train, x_test, y_train, y_test = split_data(x, y)
    preprocessor = build_preprocessor(x)
    x_train_transformed = preprocessor.fit_transform(x_train)
    x_test_transformed = preprocessor.transform(x_test)
    if hasattr(x_train_transformed, "toarray"):
        x_train_transformed = x_train_transformed.toarray()
    if hasattr(x_test_transformed, "toarray"):
        x_test_transformed = x_test_transformed.toarray()
    x_train_transformed = np.asarray(x_train_transformed, dtype=np.float32)
    x_test_transformed = np.asarray(x_test_transformed, dtype=np.float32)
    y_train_array = np.asarray(y_train, dtype=np.float32)
    y_test_array = np.asarray(y_test, dtype=np.float32)
    model = build_model(x_train_transformed.shape[1])
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )
    history = model.fit(
        x_train_transformed,
        y_train_array,
        validation_split=0.2,
        epochs=100,
        batch_size=32,
        callbacks=[early_stopping],
        verbose=1,
    )
    predictions = model.predict(x_test_transformed, verbose=0).reshape(-1)
    metrics = compute_metrics(y_test_array, predictions)
    model.save(MODELS_DIR / "keras_model.keras")
    save_preprocessor(MODELS_DIR / "keras_preprocessor.pkl", preprocessor)
    save_metrics(MODELS_DIR / "keras_metrics.json", metrics)
    plot_loss(history)
    plot_predictions(y_test_array, predictions)
    print("Keras Model Metrics")
    for key, value in metrics.items():
        print(f"{key.upper()}: {value:.4f}")
    return metrics


if __name__ == "__main__":
    main()
