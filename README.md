# Multi-Disease Prediction System using Machine Learning

## Overview

This project is a Machine Learning-based Disease Prediction System that predicts the likelihood of three major diseases: **Diabetes**, **Heart Disease**, and **Breast Cancer**. The system uses multiple classification algorithms and allows users to enter medical parameters to receive instant predictions.

## Features

* Predicts Diabetes, Heart Disease, and Breast Cancer.
* Implements multiple machine learning models:

  * Support Vector Machine (SVM)
  * Logistic Regression
  * Random Forest
  * XGBoost
* Compares model performance using accuracy scores.
* Generates classification reports for model evaluation.
* Interactive user input for real-time disease prediction.
* Data preprocessing using feature scaling with StandardScaler.

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* XGBoost

## Datasets

The project uses separate datasets for:

* Diabetes Prediction
* Heart Disease Prediction
* Breast Cancer Prediction

## How to Run

1. Install required libraries:

   ```bash
   pip install pandas numpy scikit-learn xgboost
   ```
2. Place all dataset files in the project directory.
3. Run the Python script:

   ```bash
   python main.py
   ```
4. Select a disease and provide the required medical details.

## Outcome

This project demonstrates the application of machine learning in healthcare by providing quick and accurate disease predictions based on patient data.
