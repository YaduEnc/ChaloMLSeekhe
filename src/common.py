# Yaduraj Singh | Roll No: 245UAI130
from __future__ import annotations

from pathlib import Path
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "dataset" / "raw" / "car_details.csv"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = PROJECT_ROOT / "plots"


def ensure_directories() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset() -> pd.DataFrame:
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {RAW_DATA_PATH}")
    return pd.read_csv(RAW_DATA_PATH)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [column.strip().lower() for column in cleaned.columns]
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cleaned["name"] = cleaned["name"].astype(str).str.strip()
    cleaned["fuel"] = cleaned["fuel"].astype(str).str.strip()
    cleaned["seller_type"] = cleaned["seller_type"].astype(str).str.strip()
    cleaned["transmission"] = cleaned["transmission"].astype(str).str.strip()
    cleaned["owner"] = cleaned["owner"].astype(str).str.strip()
    cleaned["brand"] = cleaned["name"].str.split().str[0]
    current_year = datetime.now().year
    cleaned["car_age"] = current_year - cleaned["year"].astype(int)
    cleaned = cleaned[(cleaned["selling_price"].notna()) & (cleaned["km_driven"].notna())]
    cleaned = cleaned[cleaned["selling_price"] > 0].reset_index(drop=True)
    return cleaned


def build_feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    selected = df[
        [
            "year",
            "km_driven",
            "fuel",
            "seller_type",
            "transmission",
            "owner",
            "brand",
            "car_age",
            "selling_price",
        ]
    ].copy()
    x = selected.drop(columns="selling_price")
    y = selected["selling_price"].astype(float)
    return x, y


def build_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    numeric_features = ["year", "km_driven", "car_age"]
    categorical_features = ["fuel", "seller_type", "transmission", "owner", "brand"]
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def split_data(
    x: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(x, y, test_size=0.2, random_state=42)


def compute_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    return {"mae": float(mae), "rmse": rmse, "r2": float(r2)}


def save_metrics(path: Path, metrics: dict[str, float]) -> None:
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def save_preprocessor(path: Path, preprocessor: ColumnTransformer) -> None:
    joblib.dump(preprocessor, path)
