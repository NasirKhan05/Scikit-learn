
# ============================================
# HOUSE PRICE PREDICTION USING SCIKIT-LEARN
# ============================================

# STEP 1: Import libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.pipeline import Pipeline


# STEP 2: Create House Dataset

data = {
    "Area": [
        800, 1000, 1200, 1500, 1800,
        2000, 2200, 2500, 2800, 3000,
        1100, 1400, 1600, 1900, 2100,
        2300, 2600, 2700, 3200, 3500
    ],

    "Bedrooms": [
        2, 2, 3, 3, 3,
        4, 4, 4, 4, 5,
        2, 3, 3, 4, 4,
        4, 5, 4, 5, 5
    ],

    "Bathrooms": [
        1, 2, 2, 2, 3,
        3, 3, 3, 4, 4,
        1, 2, np.nan, 3, 3,
        3, 4, 4, 4, 5
    ],

    "Age": [
        15, 12, 10, 8, 7,
        5, 6, 4, 3, 2,
        18, 10, 9, 6, 5,
        4, 3, 8, 2, 1
    ],

    "Distance": [
        12, 10, 9, 8, 7,
        6, 5, 5, 4, 3,
        14, 11, 9, 8, 7,
        6, 5, 7, 3, 2
    ],

    # House prices in millions of PKR
    "Price": [
        5.0, 6.0, 7.5, 9.0, 11.0,
        13.0, 14.0, 16.0, 18.0, 21.0,
        5.5, 8.0, 9.0, 12.0, 13.5,
        15.0, 18.0, 17.0, 22.0, 25.0
    ]
}

df = pd.DataFrame(data)


# STEP 3: Explore Dataset

print("\n========== DATASET ==========")
print(df)

print("\n========== FIRST 5 ROWS ==========")
print(df.head())

print("\n========== LAST 5 ROWS ==========")
print(df.tail())

print("\n========== DATASET INFORMATION ==========")
df.info()

print("\n========== STATISTICS ==========")
print(df.describe())

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== COLUMN NAMES ==========")
print(df.columns)

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())


# STEP 4: Separate Features and Target

X = df.drop("Price", axis=1)

y = df["Price"]

print("\nFeatures:")
print(X.head())

print("\nTarget:")
print(y.head())


# STEP 5: Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


# STEP 6: Create Machine Learning Pipeline

model = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("regressor", LinearRegression())
])


# STEP 7: Train Model

model.fit(X_train, y_train)

print("\nModel trained successfully!")


# STEP 8: Make Predictions

y_pred = model.predict(X_test)

print("\n========== PREDICTIONS ==========")

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print(results.round(2))


# STEP 9: Evaluate Model

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")

print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 2))


# STEP 10: Check Model Coefficients

regressor = model.named_steps["regressor"]

print("\n========== MODEL COEFFICIENTS ==========")

for feature, coefficient in zip(
    X.columns,
    regressor.coef_
):
    print(feature, ":", round(coefficient, 4))

print("Intercept:", round(regressor.intercept_, 4))


# STEP 11: Predict a New House Price

new_house = pd.DataFrame({
    "Area": [2000],
    "Bedrooms": [4],
    "Bathrooms": [3],
    "Age": [5],
    "Distance": [6]
})

predicted_price = model.predict(new_house)

print("\n========== NEW HOUSE PREDICTION ==========")

print(
    "Predicted House Price:",
    round(predicted_price[0], 2),
    "Million PKR"
)


# STEP 12: Visualize Actual vs Predicted Prices

plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    y_pred,
    color="blue",
    label="Predictions"
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual House Price (Million PKR)")
plt.ylabel("Predicted House Price (Million PKR)")

plt.title("Actual vs Predicted House Prices")

plt.legend()
plt.grid()

plt.show()


# STEP 13: Visualize Feature Coefficients

plt.figure(figsize=(8, 5))

plt.bar(
    X.columns,
    regressor.coef_
)

plt.xlabel("House Features")
plt.ylabel("Regression Coefficient")

plt.title("House Price Feature Coefficients")

plt.xticks(rotation=30)
plt.tight_layout()

plt.show()


print("\n========== PROJECT COMPLETED ==========")
