import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    
)
def diabetes_prediction():
 df = pd.read_csv("diabetes (1).csv")

 print(df.head())

# Features and Target

 X = df.drop("Outcome", axis=1)
 y = df["Outcome"]

# Train Test Split

 X_train, X_test, y_train, y_test = train_test_split(
     X,
     y,
    test_size=0.2,
    random_state=42
)

# Feature Scaling

 scaler = StandardScaler()

 X_train = scaler.fit_transform(X_train)
 X_test = scaler.transform(X_test)

# SVM

 svm_model = SVC()

 svm_model.fit(X_train, y_train)

 y_pred = svm_model.predict(X_test)

 print("\nSVM Accuracy:",accuracy_score(y_test, y_pred))

# Logistic Regression

 lr_model = LogisticRegression(max_iter=1000)

 lr_model.fit(X_train, y_train)

 y_pred = lr_model.predict(X_test)

 print("\nLogistic Regression Accuracy:",accuracy_score(y_test, y_pred))

# Random Forest

 rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

 rf_model.fit(X_train, y_train)

 y_pred = rf_model.predict(X_test)

 print("\nRandom Forest Accuracy:",accuracy_score(y_test, y_pred))


# XGBoost

 xgb_model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)

 xgb_model.fit(X_train, y_train)

 y_pred = xgb_model.predict(X_test)

 print("\nXGBoost Accuracy:",accuracy_score(y_test, y_pred))

 print("\nClassification Report")
 print(classification_report(y_test, y_pred))

# Best Model

 best_model = xgb_model

 print("\n Diabetes Prediction")

 preg = float(input("Pregnancies: "))
 glucose = float(input("Glucose: "))
 bp = float(input("Blood Pressure: "))
 skin = float(input("Skin Thickness: "))
 insulin = float(input("Insulin: "))
 bmi = float(input("BMI: "))
 dpf = float(input("Diabetes Pedigree Function: "))
 age = float(input("Age: "))

 patient_data = np.array([[
    preg,
    glucose,
    bp,
    skin,
    insulin,
    bmi,
    dpf,
    age
]])

 patient_data = scaler.transform(patient_data)

 prediction = best_model.predict(patient_data)

 

 if prediction[0] == 1:
    print("Result: Diabetes Detected")
 else:
    print("Result: No Diabetes")

#heart disease prediction

def heart_prediction():
 df = pd.read_csv("heart.csv")

 print(df.head())

# Features and Target

 X = df.drop("target", axis=1)
 y = df["target"]

# Train Test Split

 X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Feature Scaling

 scaler = StandardScaler()

 X_train = scaler.fit_transform(X_train)
 X_test = scaler.transform(X_test)

# SVM

 svm_model = SVC()

 svm_model.fit(X_train, y_train)

 svm_pred = svm_model.predict(X_test)

 print("\nSVM Accuracy:",accuracy_score(y_test, svm_pred))


# Logistic Regression

 lr_model = LogisticRegression(max_iter=1000)

 lr_model.fit(X_train, y_train)

 lr_pred = lr_model.predict(X_test)

 print("\nLogistic Regression Accuracy:",accuracy_score(y_test, lr_pred))

# Random Forest

 rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

 rf_model.fit(X_train, y_train)

 rf_pred = rf_model.predict(X_test)

 print("\nRandom Forest Accuracy:",accuracy_score(y_test, rf_pred))


# XGBoost

 xgb_model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)

 xgb_model.fit(X_train, y_train)

 xgb_pred = xgb_model.predict(X_test)

 print("\nXGBoost Accuracy:",accuracy_score(y_test, xgb_pred))

 print("\nClassification Report")
 print(classification_report(y_test, xgb_pred))

# Best Model

 best_model = xgb_model

 print("\n Heart Disease Prediction")

 age = float(input("Age: "))
 sex = float(input("Sex (1=Male, 0=Female): "))
 cp = float(input("Chest Pain Type (cp): "))
 trestbps = float(input("Resting Blood Pressure: "))
 chol = float(input("Cholesterol: "))
 fbs = float(input("Fasting Blood Sugar (>120 mg/dl =1 else 0): "))
 restecg = float(input("Rest ECG: "))
 thalach = float(input("Maximum Heart Rate Achieved: "))
 exang = float(input("Exercise Induced Angina (1=Yes,0=No): "))
 oldpeak = float(input("Oldpeak: "))
 slope = float(input("Slope: "))
 ca = float(input("Number of Major Vessels (ca): "))
 thal = float(input("Thal: "))

 patient_data = np.array([[

    age,
    sex,
    cp,
    trestbps,
    chol,
    fbs,
    restecg,
    thalach,
    exang,
    oldpeak,
    slope,
    ca,
    thal

]])

 patient_data = scaler.transform(patient_data)

 prediction = best_model.predict(patient_data)

 

 if prediction[0] == 1:
    print("Result: Heart Disease Detected")
 else:
    print("Result: No Heart Disease")


def breast_cancer_prediction():
 df = pd.read_csv("breast-cancer.csv")

 print(df.head())

# Preprocessing
 df["diagnosis"] = df["diagnosis"].map({
    "M": 1,
    "B": 0
})

 X = df.drop(["id", "diagnosis"], axis=1)
 y = df["diagnosis"]

# Train Test Split

 X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Feature Scaling

 scaler = StandardScaler()

 X_train = scaler.fit_transform(X_train)
 X_test = scaler.transform(X_test)


# SVM

 svm_model = SVC()

 svm_model.fit(X_train, y_train)

 svm_pred = svm_model.predict(X_test)

 print("\nSVM Accuracy:",accuracy_score(y_test, svm_pred))

# Logistic Regression

 lr_model = LogisticRegression(max_iter=1000)

 lr_model.fit(X_train, y_train)

 lr_pred = lr_model.predict(X_test)

 print("\nLogistic Regression Accuracy:",accuracy_score(y_test, lr_pred))

# Random Forest

 rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

 rf_model.fit(X_train, y_train)

 rf_pred = rf_model.predict(X_test)

 print("\nRandom Forest Accuracy:",accuracy_score(y_test, rf_pred))

# XGBoost

 xgb_model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)

 xgb_model.fit(X_train, y_train)

 xgb_pred = xgb_model.predict(X_test)

 print("\nXGBoost Accuracy:",  accuracy_score(y_test, xgb_pred))

 print("\nClassification Report")
 print(classification_report(y_test, xgb_pred))

# Best Model

 best_model = xgb_model

 print("\nBreast Cancer Prediction")

 patient_data = []

 for col in X.columns:
    value = float(input(f"{col}: "))
    patient_data.append(value)

 patient_data = np.array([patient_data])

 patient_data = scaler.transform(patient_data)

 prediction = best_model.predict(patient_data)

 if prediction[0] == 1:
    print("Result: Malignant Tumor (Cancer Detected)")
 else:
    print("Result: Benign Tumor (No Cancer)")

choice = int(input("""
Select Disease:
1. Diabetes
2. Heart Disease
3. Breast Cancer

Enter choice: """))

if choice == 1:
    diabetes_prediction()

elif choice == 2:
    heart_prediction()

elif choice == 3:
    breast_cancer_prediction()

else:
    print("Invalid Choice")






