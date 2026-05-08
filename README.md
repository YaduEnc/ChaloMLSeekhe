Yaduraj Singh | Roll No: 245UAI130

# Used Car Price Prediction

## Overview

This project predicts the selling price of a used car using machine learning. The work is based on a real used-car listings dataset and compares two regression approaches:

- Linear Regression
- TensorFlow/Keras Neural Network

The main goal is to estimate the `selling_price` of a car from features such as manufacturing year, kilometers driven, fuel type, seller type, transmission, owner category, and brand.

## Real-Life Use Case

Used car price prediction is useful for:

- Buyers who want to know whether a listed car is overpriced or fairly priced
- Sellers who want to estimate a reasonable resale value
- Dealers who want quick price estimation support
- Online automobile platforms that want automated valuation systems

## Problem Statement

The used car market contains cars with different ages, conditions, fuel types, and ownership histories. Because of this, fixing a fair selling price manually is difficult. This project uses machine learning to learn pricing patterns from historical listings and predict the expected selling price of a used car.

## Dataset Information

- Dataset: Used Cars Dataset
- Source: [Public Gist Mirror of Car Details CSV](https://gist.github.com/KolliTeja/e94cb7d5189f39b70114807f63e313d4)
- Local file: `dataset/raw/car_details.csv`
- Type: Regression dataset

### Dataset Columns

- `name`: full name of the car
- `year`: manufacturing year
- `selling_price`: target value
- `km_driven`: total kilometers driven
- `fuel`: fuel type
- `seller_type`: dealer or individual
- `transmission`: manual or automatic
- `owner`: ownership category

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- TensorFlow / Keras
- Joblib

## Project Structure

```text
ChaloMLSeekhe/
├── dataset/
│   ├── raw/
│   │   └── car_details.csv
│   └── processed/
├── models/
│   ├── linear_regression_pipeline.pkl
│   ├── linear_metrics.json
│   ├── keras_model.keras
│   ├── keras_preprocessor.pkl
│   └── keras_metrics.json
├── plots/
│   ├── linear_actual_vs_predicted.png
│   ├── keras_actual_vs_predicted.png
│   └── keras_loss_curve.png
├── report/
│   └── project_report.md
├── src/
│   ├── common.py
│   ├── download_dataset.py
│   ├── train_linear_regression.py
│   ├── train_keras_model.py
│   └── run_project.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Data Preprocessing

The preprocessing pipeline performs the following steps:

1. Load the dataset
2. Standardize column names
3. Remove duplicate rows
4. Clean text-based categorical values
5. Extract car brand from car name
6. Create `car_age` from the current year and the manufacturing year
7. Split data into training and testing sets
8. Scale numerical features
9. One-hot encode categorical features

## Features Used for Training

- `year`
- `km_driven`
- `fuel`
- `seller_type`
- `transmission`
- `owner`
- `brand`
- `car_age`

## Models Implemented

### 1. Linear Regression

This model is used as a baseline regression model. It helps measure how much of the price variation can be explained through a simple linear relationship.

### 2. TensorFlow/Keras Neural Network

This model uses dense layers to learn more complex non-linear patterns from the processed input tensors.

## Evaluation Metrics

The models are evaluated using:

- MAE
- RMSE
- R² Score

## Obtained Results

### Linear Regression

- MAE: `203846.14`
- RMSE: `629572.31`
- R²: `0.4352`

### Keras Neural Network

- MAE: `231487.61`
- RMSE: `749198.25`
- R²: `0.2001`

### Result Summary

For this dataset, the Linear Regression model performed better than the Keras model. This shows that a simpler baseline can sometimes be stronger than a deeper model when the dataset is small or limited in features.

## Installation Guide

### 1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

## How to Run the Project

### Download the dataset

```bash
python3 src/download_dataset.py
```

### Run the full project

```bash
python3 src/run_project.py
```

### Run only Linear Regression

```bash
python3 src/train_linear_regression.py
```

### Run only Keras model

```bash
python3 src/train_keras_model.py
```

## Output Files

### Model Files

- `models/linear_regression_pipeline.pkl`
- `models/keras_preprocessor.pkl`
- `models/keras_model.keras`

### Metric Files

- `models/linear_metrics.json`
- `models/keras_metrics.json`

### Plot Files

- `plots/linear_actual_vs_predicted.png`
- `plots/keras_actual_vs_predicted.png`
- `plots/keras_loss_curve.png`

## Report

The project report is available in:

- `report/project_report.md`

It contains the abstract, introduction, dataset description, methodology, tools used, real-life use case, and conclusion.

## Repository Submission Checklist

- Code included
- Dataset included
- Project report included
- Outputs generated
- README included
- Repository ready to be public

## Conclusion

This project demonstrates a complete machine learning workflow for used car price prediction. It includes data preprocessing, feature engineering, model training, evaluation, and result comparison. The project also shows that simple regression models can perform competitively on practical real-world datasets.
