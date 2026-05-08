# Yaduraj Singh | Roll No: 245UAI130
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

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
    split_data,
)


def plot_predictions(y_test, y_pred, output_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.6)
    plt.xlabel("Actual Selling Price")
    plt.ylabel("Predicted Selling Price")
    plt.title("Linear Regression: Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main() -> dict[str, float]:
    ensure_directories()
    df = clean_dataset(load_dataset())
    x, y = build_feature_frame(df)
    x_train, x_test, y_train, y_test = split_data(x, y)
    preprocessor = build_preprocessor(x)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LinearRegression()),
        ]
    )
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    metrics = compute_metrics(y_test, predictions)
    joblib.dump(pipeline, MODELS_DIR / "linear_regression_pipeline.pkl")
    save_metrics(MODELS_DIR / "linear_metrics.json", metrics)
    plot_predictions(y_test, predictions, PLOTS_DIR / "linear_actual_vs_predicted.png")
    print("Linear Regression Metrics")
    for key, value in metrics.items():
        print(f"{key.upper()}: {value:.4f}")
    return metrics


if __name__ == "__main__":
    main()
