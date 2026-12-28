# Scikit-Learn ML Pipeline Playbook

## Trainable, testable Scikit-Learn pipeline for binary classification — runnable in <10 minutes

This playbook guides you through building a robust and production-ready machine learning pipeline using Scikit-Learn, Pandas, and Joblib. It's designed to be simple, reproducible, and easy to integrate into CI/CD workflows.

## Audience and Prerequisites

**Audience:** Data scientists, ML engineers, software developers interested in MLOps, or anyone looking for a practical, runnable example of an ML pipeline.

**Prerequisites:**

*   Python 3.10+ installed
*   `pip` (Python package installer)
*   `git` (for cloning the repository)

## Quick Start

Follow these commands from the repository root to get the pipeline running:

1.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
2.  **Prepare the synthetic data:**
    ```bash
    python programs/01_prepare_data.py
    ```
    *This will create `data/sample_sales.csv`.*
3.  **Train the model:**
    ```bash
    python programs/02_train_model.py
    ```
    *This will train the pipeline and save `models/model.joblib` and `outputs/verification_scikit.json`.*
4.  **Evaluate the model:**
    ```bash
    python programs/03_evaluate_model.py
    ```
    *This will evaluate the model on a test set and save `outputs/metrics.json`.*
5.  **Perform a sample prediction:**
    ```bash
    python programs/04_predict_example.py
    ```
    *This will load the model and print a prediction for a new data point.*

## Step-by-Step Explanation

Each script in the `programs/` directory serves a distinct purpose in the ML pipeline.

### 1. `01_prepare_data.py`: Data Generation

This script is responsible for creating a synthetic dataset, `sample_sales.csv`, which will be used for training and evaluation. It generates 1000 rows with a mix of numerical and categorical features, along with a binary target variable.

```python
# programs/01_prepare_data.py
# ... imports and setup ...

# Generate synthetic data
np.random.seed(42)
num_rows = 1000
data = {
    'id': np.arange(num_rows),
    'feature1': np.random.rand(num_rows) * 100, # Float feature
    'feature2': np.random.randint(10, 1000, num_rows), # Int feature
    'category': np.random.choice(['A', 'B', 'C'], num_rows), # Categorical feature
    'target': np.random.randint(0, 2, num_rows) # Binary target (0 or 1)
}
df = pd.DataFrame(data)

# Save to CSV
output_dir = 'data'
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, 'sample_sales.csv')
df.to_csv(output_path, index=False)
print(f"Generated {num_rows} rows and saved to {output_path}")
print("First 5 rows:\n", df.head())
```

### 2. `02_train_model.py`: Model Training

This is the core training script. It loads the prepared data, splits it into training and testing sets, defines a robust preprocessing pipeline using `ColumnTransformer` (for handling numerical and categorical features), and then combines this with a `RandomForestClassifier` into a single `sklearn.pipeline.Pipeline`. The trained pipeline is then saved using `joblib`.

**Key Code Snippet: The Scikit-Learn Pipeline**

```python
# programs/02_train_model.py
# ... imports and data loading ...

numeric_features = ['feature1', 'feature2']
categorical_features = ['category']

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Create a preprocessor using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Create the full pipeline
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42))
])

# Train the model
model_pipeline.fit(X_train, y_train)
print("Model training complete.")

# Save the model
model_output_dir = 'models'
os.makedirs(model_output_dir, exist_ok=True)
joblib.dump(model_pipeline, os.path.join(model_output_dir, 'model.joblib'))
print(f"Model saved to {os.path.join(model_output_dir, 'model.joblib')}")

# ... verification JSON saving ...
```

### 3. `03_evaluate_model.py`: Model Evaluation

After training, it's crucial to evaluate the model's performance. This script loads the saved model, predicts on the held-out test set (ensuring reproducibility by using the same `random_state` as in training), and calculates common binary classification metrics such as accuracy, precision, recall, F1-score, and ROC AUC. These metrics are then printed and saved to `outputs/metrics.json`.

```python
# programs/03_evaluate_model.py
# ... imports, data loading, train-test split ...

# Load the trained model
model = joblib.load(os.path.join('models', 'model.joblib'))
print("Model loaded successfully.")

# Make predictions on the test set
y_pred = model.predict(X_test)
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
output_dir = 'outputs'
os.makedirs(output_dir, exist_ok=True)
with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=4)
print(f"Metrics saved to {os.path.join(output_dir, 'metrics.json')}")
```

### 4. `04_predict_example.py`: Sample Prediction

This script demonstrates how to load the trained model and use it to make predictions on new, unseen data. It creates a synthetic sample input (a Pandas DataFrame with the same feature structure as the training data) and prints the model's prediction.

```python
# programs/04_predict_example.py
# ... imports ...

# Load the trained model
model = joblib.load(os.path.join('models', 'model.joblib'))
print("Model loaded for prediction.")

# Create a sample input for prediction
sample_data = pd.DataFrame({
    'feature1': [55.0],    # Example float
    'feature2': [500],     # Example int
    'category': ['B']      # Example category
})

# Perform prediction
prediction = model.predict(sample_data)
prediction_proba = model.predict_proba(sample_data)[:, 1]

print("\n--- Sample Prediction ---")
print(f"Input data:\n{sample_data}")
print(f"Predicted class: {prediction[0]}")
print(f"Predicted probability of class 1: {prediction_proba[0]:.4f}")
```

## Evaluation & Metrics

For binary classification, we track several key metrics to assess model performance:

*   **Accuracy:** The proportion of correctly classified instances out of the total instances. (`(TP + TN) / (TP + TN + FP + FN)`) 
*   **Precision:** The proportion of positive identifications that were actually correct. Useful when the cost of False Positives is high. (`TP / (TP + FP)`) 
*   **Recall (Sensitivity):** The proportion of actual positives that were identified correctly. Useful when the cost of False Negatives is high. (`TP / (TP + FN)`) 
*   **F1-Score:** The harmonic mean of precision and recall. A good balance between the two. (`2 * (Precision * Recall) / (Precision + Recall)`) 
*   **ROC AUC (Receiver Operating Characteristic Area Under the Curve):** Measures the ability of a classifier to distinguish between classes. A value of 1.0 means perfect separation, 0.5 means no better than random guessing.

These metrics are computed in `03_evaluate_model.py` and saved to `outputs/metrics.json`.

## Saving and Loading Model

Model persistence is handled using Scikit-Learn's recommended `joblib` library. `joblib` is more efficient than `pickle` for large NumPy arrays, making it ideal for Scikit-Learn models.

*   **Saving:** `joblib.dump(model_pipeline, 'models/model.joblib')`
*   **Loading:** `model = joblib.load('models/model.joblib')`

This ensures that the trained model can be re-used for inference without retraining, which is essential for deployment.

## CI & Verification

The repository includes a GitHub Actions workflow (`.github/workflows/ci.yml`) to ensure the pipeline remains runnable and produces expected outputs.

**What the GitHub Action checks:**

The CI workflow performs the following steps:

1.  Sets up Python 3.10.
2.  Installs all dependencies listed in `requirements.txt`.
3.  Executes `programs/01_prepare_data.py`.
4.  Executes `programs/02_train_model.py`.
5.  Executes `programs/03_evaluate_model.py`.
6.  Executes `pytest tests/test_run_pipeline.py`.

The workflow will fail if any of these scripts return a non-zero exit code or if the `pytest` assertions fail.

**Verification JSON Keys:**

*   `02_train_model.py` generates `outputs/verification_scikit.json` which contains:
    *   `script`: Identifies the originating script.
    *   `model_exists`: A boolean indicating if `models/model.joblib` was successfully created.
    *   `n_train_rows`: The number of rows used for training.

These verification files, along with `outputs/metrics.json`, allow the CI system and developers to quickly assert the health and output integrity of the pipeline.

## Interview Q&A

Here are some common questions related to ML pipelines and Scikit-Learn:

1.  **What's the difference between `fit()` and `predict()` in Scikit-Learn?**
    *   `fit()`: Learns the parameters of a model from the training data.
    *   `predict()`: Uses the learned model parameters to make predictions on new data.

2.  **Why is cross-validation important?**
    *   It helps assess how well a model will generalize to an independent dataset, reducing the risk of overfitting or underfitting by evaluating the model on multiple subsets of the data.

3.  **Explain the bias-variance trade-off.**
    *   **Bias:** Error from erroneous assumptions in the learning algorithm (e.g., assuming linearity when data is non-linear). High bias implies underfitting.
    *   **Variance:** Error from sensitivity to small fluctuations in the training set. High variance implies overfitting.
    *   The trade-off is finding a model complexity that minimizes both.

4.  **How do you serialize/deserialize models, and why is it necessary?**
    *   Serialization converts a model object into a byte stream (e.g., using `joblib` or `pickle`) for storage. Deserialization reconstructs the object. It's necessary to save trained models for later use without retraining, especially in production.

5.  **What is feature engineering?**
    *   The process of using domain knowledge to extract new features from raw data. It aims to improve model performance by providing more informative inputs, e.g., creating polynomial features or combining existing ones.

6.  **When would you use `ColumnTransformer` in a pipeline?**
    *   When different types of features (e.g., numerical, categorical, text) require different preprocessing steps. `ColumnTransformer` allows applying specific transformers to specific columns and concatenating their outputs, ensuring a clean and organized preprocessing pipeline.

## Exercises

Challenge yourself with these progressive exercises:

1.  **Add Hyperparameter Tuning:** Modify `02_train_model.py` to include hyperparameter tuning (e.g., using `GridSearchCV` or `RandomizedSearchCV`) for the `RandomForestClassifier`. Remember to save the best model found.
2.  **Swap Classifier:** Replace `RandomForestClassifier` with a different classifier (e.g., `GradientBoostingClassifier` or `LogisticRegression`) in `02_train_model.py`. Observe the impact on evaluation metrics in `03_evaluate_model.py`.
3.  **Containerize the Pipeline:** Create a `Dockerfile` that sets up the environment and runs the entire pipeline (prepare, train, evaluate) in a Docker container. This is a crucial step towards production deployment.

### Confusion Matrix Example

For visualizing model performance beyond metrics, a confusion matrix is invaluable. While not generated by default in `03_evaluate_model.py` to keep it minimal, you can easily extend it. 

**To generate a confusion matrix:**

Add the following code to `03_evaluate_model.py` after `y_pred` is calculated:

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# ... existing evaluation code ...

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix')

# Save the plot
playbook_examples_dir = 'playbook_examples'
os.makedirs(playbook_examples_dir, exist_ok=True)
plt.savefig(os.path.join(playbook_examples_dir, 'confusion_matrix.png'))
plt.close() # Close the plot to free memory
print(f"Confusion matrix saved to {os.path.join(playbook_examples_dir, 'confusion_matrix.png')}")
```

This will create a `confusion_matrix.png` in the `playbook_examples/` directory. 
