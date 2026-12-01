
# ==========================================
# STUDENT PERFORMANCE PREDICTION
# Machine Learning Project
# ==========================================

# STEP 1: Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score

from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# STEP 2: Load Dataset

df = pd.read_csv("student_performance_dataset_v2_10000.csv")

print("Original Dataset:")
print(df.head())

print("\nDataset Shape:", df.shape)


# STEP 3: Data Cleaning

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Rows:", df.duplicated().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Remove rows where target value is missing
df = df.dropna(subset=['exam_score'])

print("\nDataset Shape After Cleaning:", df.shape)


# STEP 4: Feature Selection

# Select useful input features
features = [
    'age',
    'attendance_rate',
    'study_hours_per_week',
    'previous_gpa',
    'assignment_score',
    'sleep_hours_per_night'
]

target = 'exam_score'

# Check that required columns exist
missing_columns = [
    col for col in features + [target]
    if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns in dataset: {missing_columns}")

X = df[features]
y = df[target]

# Convert selected columns to numeric values
X = X.apply(pd.to_numeric, errors='coerce')
y = pd.to_numeric(y, errors='coerce')

# Remove rows with invalid target values
valid_rows = y.notna()
X = X.loc[valid_rows]
y = y.loc[valid_rows]

print("\nSelected Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())


# STEP 5: Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# STEP 6: Preprocessing and Feature Selection

# Fill missing feature values using median
# Select the 5 most useful features

k_features = min(5, X_train.shape[1])

preprocessing = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('feature_selection', SelectKBest(
        score_func=f_regression,
        k=k_features
    ))
])


# STEP 7: Model Selection

models = {
    'Linear Regression': LinearRegression(),

    'Random Forest': RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),

    'Gradient Boosting': GradientBoostingRegressor(
        random_state=42
    )
}

best_model = None
best_score = float('inf')
best_name = None

print("\nMODEL COMPARISON")

for name, algorithm in models.items():

    pipeline = Pipeline([
        ('preprocessing', preprocessing),
        ('model', algorithm)
    ])

    # Five-fold cross-validation for all four metrics

    mae_scores = cross_val_score(
        pipeline, X_train, y_train,
        cv=5, scoring='neg_mean_absolute_error'
    )

    mse_scores = cross_val_score(
        pipeline, X_train, y_train,
        cv=5, scoring='neg_mean_squared_error'
    )

    r2_scores = cross_val_score(
        pipeline, X_train, y_train,
        cv=5, scoring='r2'
    )

    acuracy_scores = 100-(-mae_scores.mean()/y_train.mean()*100)  # Calculate accuracy based on MAE
    # Convert negative scores into positive values

    mean_mae = -mae_scores.mean()
    mean_mse = -mse_scores.mean()
    mean_rmse = np.sqrt(mean_mse)
    mean_r2 = r2_scores.mean()
    mean_accuracy = acuracy_scores.mean()

    print("\n", name)
    print("MAE:", round(mean_mae, 2))
    print("MSE:", round(mean_mse, 2))
    print("RMSE:", round(mean_rmse, 2))
    print("R2 Score:", round(mean_r2, 4))
    print("Accuracy:", round(acuracy_scores.mean(), 4))

    # Select the model with the lowest MAE

    if mean_mae < best_score:
        best_score = mean_mae
        best_model = pipeline
        best_name = name


print("\nBest Model:", best_name)



# STEP 8: Train Best Model

best_model.fit(X_train, y_train)

print("\nModel Training Completed!")


# STEP 9: Identify Selected Features

selector = best_model.named_steps[
    'preprocessing'
].named_steps['feature_selection']

selected_features = X_train.columns[
    selector.get_support()
]

print("\nFinal Selected Features:")
print(list(selected_features))


# STEP 10: Make Predictions

y_pred = best_model.predict(X_test)

print("\nActual Scores:")
print(y_test.head(10).to_list())

print("\nPredicted Scores:")
print(np.round(y_pred[:10], 2))


# STEP 11: Evaluate Model Performance

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")

print("Mean Absolute Error:", round(mae, 2))
print("Mean Squared Error:", round(mse, 2))
print("Root Mean Squared Error:", round(rmse, 2))
print("R2 Score:", round(r2, 4))
print("Accuracy:", round(acuracy_scores.mean(), 4))


# STEP 12: Visualize Actual vs Predicted Scores

plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    y_pred,
    color='blue',
    alpha=0.5
)

low = min(y_test.min(), y_pred.min())
high = max(y_test.max(), y_pred.max())

plt.plot(
    [low, high],
    [low, high],
    color='red',
    linestyle='--'
)

plt.xlabel("Actual Exam Scores")
plt.ylabel("Predicted Exam Scores")

plt.title("Actual vs Predicted Exam Scores")

plt.grid(True)
plt.tight_layout()

plt.show()


print("\nPROJECT COMPLETED SUCCESSFULLY!")


#save the best model to a file
import joblib

joblib.dump(best_model, 'model.pkl')
print("\nBest model saved successfully!")