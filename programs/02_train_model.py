import pandas as pd
import joblib
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

def train_model():
    """
    Loads data, builds a Scikit-Learn pipeline, trains the model,
    and saves it to models/model.joblib.
    It also writes verification outputs to outputs/verification_scikit.json.
    """
    # Ensure directories exist
    models_dir = 'models'
    outputs_dir = 'outputs'
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)

    # Load data
    data_path = os.path.join('data', 'sample_sales.csv')
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}. Please run 01_prepare_data.py first.")
        exit(1)
    df = pd.read_csv(data_path)

    # Define features (X) and target (y)
    X = df.drop(['id', 'target'], axis=1)
    y = df['target']

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Data split: {len(X_train)} training rows, {len(X_test)} test rows.")

    # Define preprocessing steps
    numeric_features = ['feature1', 'feature2']
    categorical_features = ['category']

    # Create a preprocessing pipeline for numerical features
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')), # Impute missing numerical values with the mean
        ('scaler', StandardScaler()) # Scale numerical features
    ])

    # Create a preprocessing pipeline for categorical features
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')), # Impute missing categorical values with the most frequent
        ('onehot', OneHotEncoder(handle_unknown='ignore')) # One-hot encode categorical features
    ])

    # Combine preprocessing steps using ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    # Create the full pipeline: Preprocessor + Classifier
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(random_state=42)) # RandomForestClassifier as the estimator
    ])

    # Train the model
    print("Training model...")
    model_pipeline.fit(X_train, y_train)
    print("Model training complete.")

    # Save the trained model
    model_path = os.path.join(models_dir, 'model.joblib')
    joblib.dump(model_pipeline, model_path)
    print(f"Model saved to {model_path}")

    # Write verification JSON
    verification_data = {
        'script': '02_train_model',
        'model_exists': os.path.exists(model_path),
        'n_train_rows': len(X_train)
    }
    verification_path = os.path.join(outputs_dir, 'verification_scikit.json')
    with open(verification_path, 'w') as f:
        json.dump(verification_data, f, indent=4)
    print(f"Verification data saved to {verification_path}")

if __name__ == '__main__':
    train_model()
