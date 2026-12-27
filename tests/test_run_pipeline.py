import subprocess
import os
import json
import pytest
import pandas as pd # Added for reading CSV in test

# Define paths to ensure consistency
data_file = 'data/sample_sales.csv'
model_file = 'models/model.joblib'
metrics_file = 'outputs/metrics.json'
verification_file = 'outputs/verification_scikit.json'

# Helper function to clean up files after tests
@pytest.fixture(scope="module", autouse=True)
def cleanup_files():
    # Ensure directories exist for cleanup if they were never created
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)

    # Initial cleanup
    for f in [data_file, model_file, metrics_file, verification_file]:
        if os.path.exists(f): os.remove(f)

    yield

    # Final cleanup after all tests in the module are done
    for f in [data_file, model_file, metrics_file, verification_file]:
        if os.path.exists(f): os.remove(f)
    # Optionally remove directories if empty and created by tests
    for d in ['data', 'models', 'outputs']:
        if os.path.exists(d) and not os.listdir(d):
            os.rmdir(d)

def run_script(script_path):
    """Helper to run a Python script and check its return code."""
    result = subprocess.run(['python', script_path], capture_output=True, text=True, check=False)
    print(f"\n--- Output of {script_path} ---")
    print(result.stdout)
    if result.stderr: print(result.stderr)
    return result

def test_full_pipeline_run():
    """
    Runs the entire ML pipeline sequentially and asserts the existence
    and basic validity of output files.
    """
    # 1. Run data preparation
    print("Running 01_prepare_data.py...")
    result_prepare = run_script('programs/01_prepare_data.py')
    assert result_prepare.returncode == 0, f"01_prepare_data.py failed: {result_prepare.stderr}"
    assert os.path.exists(data_file), f"Data file {data_file} not created."
    df = pd.read_csv(data_file)
    assert len(df) == 1000, "Generated CSV does not have 1000 rows."
    assert all(col in df.columns for col in ['id', 'feature1', 'feature2', 'category', 'target']), "Missing expected columns in CSV."
    print(f"Data preparation successful. {data_file} exists.")

    # 2. Run model training
    print("Running 02_train_model.py...")
    result_train = run_script('programs/02_train_model.py')
    assert result_train.returncode == 0, f"02_train_model.py failed: {result_train.stderr}"
    assert os.path.exists(model_file), f"Model file {model_file} not created."
    assert os.path.exists(verification_file), f"Verification file {verification_file} not created."

    with open(verification_file, 'r') as f:
        verification_data = json.load(f)
    assert verification_data.get('script') == '02_train_model'
    assert verification_data.get('model_exists') is True
    assert isinstance(verification_data.get('n_train_rows'), int) and verification_data.get('n_train_rows') > 0
    print(f"Model training successful. {model_file} and {verification_file} exist and are valid.")

    # 3. Run model evaluation
    print("Running 03_evaluate_model.py...")
    result_evaluate = run_script('programs/03_evaluate_model.py')
    assert result_evaluate.returncode == 0, f"03_evaluate_model.py failed: {result_evaluate.stderr}"
    assert os.path.exists(metrics_file), f"Metrics file {metrics_file} not created."

    with open(metrics_file, 'r') as f:
        metrics = json.load(f)
    assert 'accuracy' in metrics and isinstance(metrics['accuracy'], float)
    assert 'n_test_rows' in metrics and isinstance(metrics['n_test_rows'], int) and metrics['n_test_rows'] > 0
    # Check basic metric validity (e.g., accuracy between 0 and 1)
    assert 0.0 <= metrics['accuracy'] <= 1.0
    print(f"Model evaluation successful. {metrics_file} exists and is valid.")

    # 4. Run prediction example
    print("Running 04_predict_example.py...")
    result_predict = run_script('programs/04_predict_example.py')
    assert result_predict.returncode == 0, f"04_predict_example.py failed: {result_predict.stderr}"
    print("Prediction example successful.")

    print("Full pipeline run and verification successful!")
