# Yaduraj Singh | Roll No: 245UAI130
import json

from train_keras_model import main as run_keras_model
from train_linear_regression import main as run_linear_model


def main() -> None:
    linear_metrics = run_linear_model()
    keras_metrics = run_keras_model()
    summary = {
        "linear_regression": linear_metrics,
        "keras_model": keras_metrics,
    }
    print("Project Summary")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
