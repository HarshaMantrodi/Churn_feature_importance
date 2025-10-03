import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("All libraries imported successfully.")

# --- 1. Load the Dataset ---
try:
    df = pd.read_csv('Churn_Modelling.csv')
    print("Dataset 'Churn_Modelling.csv' loaded successfully.")
    print("First 5 rows of the dataset:")
    print(df.head())
except FileNotFoundError:
    print("Error: 'Churn_Modelling.csv' not found. Please make sure the file is in the correct directory.")
    exit()

# --- 2. Data Exploration and Preprocessing ---

# Drop columns that are not useful for prediction
df = df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1)
print("\nDropped irrelevant columns. Data shape:", df.shape)

# Define the target variable (y) and features (X)
X = df.drop('Exited', axis=1)
y = df['Exited']

# Identify categorical and numerical features
categorical_features = ['Geography', 'Gender']
numerical_features = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary']

print(f"\nCategorical features: {categorical_features}")
print(f"Numerical features: {numerical_features}")

# --- 3. Feature Engineering & Building a Preprocessing Pipeline ---

# Create a preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(), categorical_features)
    ],
    remainder='passthrough'
)

print("\nCreated preprocessing pipeline.")

# --- 4. Split Data into Training and Testing Sets ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Data split into training and testing sets.")
print(f"Training set shape: {X_train.shape}")
print(f"Testing set shape: {X_test.shape}")


# --- 5. Build and Train Machine Learning Models ---

# Model A: Logistic Regression (as a baseline)
print("\n--- Training Model A: Logistic Regression ---")
lr_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                              ('classifier', LogisticRegression(random_state=42))])
lr_pipeline.fit(X_train, y_train)
print("Logistic Regression model trained successfully.")


# Model B: RandomForest Classifier (Powerful and available in Scikit-learn)
print("\n--- Training Model B: Random Forest Classifier ---")
rf_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                               ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))])
rf_pipeline.fit(X_train, y_train)
print("Random Forest model trained successfully.")


# --- 6. Evaluate the Models ---

# Evaluate Logistic Regression
print("\n--- Logistic Regression Evaluation ---")
y_pred_lr = lr_pipeline.predict(X_test)
accuracy_lr = accuracy_score(y_test, y_pred_lr)
print(f"Accuracy: {accuracy_lr:.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred_lr))

# Evaluate RandomForest
print("\n--- Random Forest Classifier Evaluation ---")
y_pred_rf = rf_pipeline.predict(X_test)
accuracy_rf = accuracy_score(y_test, y_pred_rf)
print(f"Accuracy: {accuracy_rf:.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred_rf))


# --- 7. Feature Importance (from RandomForest) ---
# This is a key deliverable for providing business recommendations

try:
    # Get the feature names after one-hot encoding
    ohe_feature_names = rf_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_features)
    all_feature_names = np.concatenate([np.array(numerical_features), ohe_feature_names])

    # Get feature importances from the trained RandomForest model
    importances = rf_pipeline.named_steps['classifier'].feature_importances_
    feature_importance_df = pd.DataFrame({'feature': all_feature_names, 'importance': importances})
    feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False)

    print("\n--- Top 10 Most Important Features for Predicting Churn (from Random Forest) ---")
    print(feature_importance_df.head(10))

    # Plotting feature importances
    plt.figure(figsize=(10, 6))
    sns.barplot(x='importance', y='feature', data=feature_importance_df.head(10))
    plt.title('Top 10 Feature Importances for Churn Prediction')
    plt.xlabel('Importance Score')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig('churn_feature_importance.png')
    print("\nSaved feature importance plot to 'churn_feature_importance.png'")

except Exception as e:
    print(f"\nCould not generate feature importance plot. Error: {e}")

print("\nScript finished. You can now use these results for your insights dashboard and business recommendations.")