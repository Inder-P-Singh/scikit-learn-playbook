
import importlib.util
from pathlib import Path

import pandas as pd


MODULE_PATH = Path(__file__).resolve().parents[1] / "programs" / "01_prepare_data.py"

spec = importlib.util.spec_from_file_location("prepare_data_module", MODULE_PATH)
prepare_data_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_data_module)

prepare_data = prepare_data_module.prepare_data


def test_prepare_data_custom_rows_and_output_dir(tmp_path):
    output_dir = tmp_path / "custom_data"

    df = prepare_data(num_rows=10, output_dir=str(output_dir))

    csv_file = output_dir / "sample_sales.csv"

    assert len(df) == 10
    assert list(df.columns) == [
        "id", "feature1", "feature2", "category", "target"
    ]
    assert csv_file.exists()

    saved_df = pd.read_csv(csv_file)
    assert len(saved_df) == 10
