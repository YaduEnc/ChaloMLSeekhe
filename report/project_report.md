Yaduraj Singh | Roll No: 245UAI130

# Used Car Price Prediction Project Report

## Abstract

This project predicts the selling price of used cars using machine learning. A real used-car dataset containing car name, manufacturing year, kilometers driven, fuel type, seller type, transmission type, and ownership history was used for model development. Two approaches were implemented: Linear Regression and a TensorFlow/Keras Neural Network. The objective was to compare a classical regression baseline with a deep learning model for a practical automobile pricing problem.

## Introduction

Used car price prediction is a practical regression problem in the automobile market. The price of a used vehicle depends on many factors such as age, fuel type, transmission, ownership history, and distance traveled. Accurate price prediction can help buyers, sellers, and dealers make better decisions.

## Objective

- To preprocess and analyze a real used-car dataset
- To build a Linear Regression baseline
- To build a TensorFlow/Keras regression model
- To compare model performance using standard regression metrics

## Dataset Description

- Dataset: Used Cars Dataset
- Source: Public mirror of a used-car listing dataset
- File: `car_details.csv`
- Main columns:
  - `name`
  - `year`
  - `selling_price`
  - `km_driven`
  - `fuel`
  - `seller_type`
  - `transmission`
  - `owner`

## Methodology

The dataset is cleaned by removing duplicates, standardizing text values, and dropping rows with missing target values. A new feature called `car_age` is created from the manufacturing year. The brand name is extracted from the first word of the car name. Numerical features are scaled, categorical features are one-hot encoded, and the data is divided into training and test sets.

The first model is Linear Regression. It provides a simple baseline and helps measure how much of the pricing pattern can be explained linearly.

The second model is a feed-forward neural network built with TensorFlow/Keras. It is trained on the transformed tensor inputs created after preprocessing.

## Tools and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- TensorFlow / Keras

## Evaluation Metrics

- Mean Absolute Error
- Root Mean Squared Error
- R² Score

## Expected Outcome

The project is expected to produce a working price prediction system and a comparison between a traditional machine learning model and a neural network model. The final outputs include saved models, plots, and evaluation reports.

## Real-Life Use Case

This system can support second-hand vehicle marketplaces, car dealers, and individual sellers by providing a price estimate for a car based on its attributes. It can also be extended into a web application for instant price prediction.

## Conclusion

This project demonstrates how machine learning can be applied to a real-world regression problem. It also shows the difference between a simple baseline method and a neural network approach using TensorFlow/Keras.

## References

1. Used car dataset mirror: [KolliTeja Gist](https://gist.github.com/KolliTeja/e94cb7d5189f39b70114807f63e313d4)
2. TensorFlow documentation: [https://www.tensorflow.org/](https://www.tensorflow.org/)
3. Scikit-learn documentation: [https://scikit-learn.org/](https://scikit-learn.org/)
