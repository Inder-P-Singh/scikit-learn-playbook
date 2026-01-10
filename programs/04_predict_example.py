import pandas as pd
import joblib
import os

def predict_example():
    """
    Loads the trained model and performs a sample prediction.
    """
    # Load the trained model
    model_path = os.path.join('models', 'model.joblib')
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}. Please run 02_train_model.py first.")
        exit(1)
    model = joblib.load(model_path)
    print("Model loaded for prediction.")

    # Create a sample input for prediction (ensure it matches original feature structure)
    # Example with one NaN value to show imputer working
    sample_data = pd.DataFrame({
        'feature1': [55.0],      # Example float
        'feature2': [500],       # Example int
        'category': ['B']        # Example category
    })

    # Perform prediction
    prediction = model.predict(sample_data)
    prediction_proba = model.predict_proba(sample_data)[:, 1]

    print("\n--- Sample Prediction ---")
    print(f"Input data:\n{sample_data}")
    print(f"Predicted class: {prediction[0]}")
    print(f"Predicted probability of class 1: {prediction_proba[0]:.4f}")

if __name__ == '__main__':
    predict_example()
