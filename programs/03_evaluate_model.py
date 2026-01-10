import pandas as pd
import joblib
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def evaluate_model():
    """
    Loads the trained model, evaluates it on the test set, prints metrics,
    and saves them to outputs/metrics.json.
    """
    # Ensure outputs directory exists
    outputs_dir = 'outputs'
    os.makedirs(outputs_dir, exist_ok=True)

    # Load data (to re-create the same train/test split)
    data_path = os.path.join('data', 'sample_sales.csv')
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}. Please run 01_prepare_data.py first.")
        exit(1)
    df = pd.read_csv(data_path)

    X = df.drop(['id', 'target'], axis=1)
    y = df['target']
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Using {len(X_test)} test rows for evaluation.")

    # Load the trained model
    model_path = os.path.join('models', 'model.joblib')
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}. Please run 02_train_model.py first.")
        exit(1)
    model = joblib.load(model_path)
    print("Model loaded successfully.")

    # Make predictions on the test set
    y_pred = model.predict(X_test)
    # Get probabilities for ROC AUC
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'n_test_rows': len(y_test)
    }

    print("\n--- Model Evaluation Metrics ---")
    for metric, value in metrics.items():
        print(f"{metric.replace('_', ' ').capitalize()}: {value:.4f}")

    # Save metrics to JSON
    metrics_path = os.path.join(outputs_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to {metrics_path}")

if __name__ == '__main__':
    evaluate_model()
