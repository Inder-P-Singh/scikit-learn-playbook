import pandas as pd
import numpy as np
import os

def prepare_data(num_rows: int = 1000, output_dir: str = "data"):
    """
    Generates a synthetic dataset with a learnable signal between features and the binary target,
    then saves it to data/sample_sales.csv.
    """
    np.random.seed(42)  # reproducible

    # Ensure data directory exists
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "sample_sales.csv")

    # 1) Generate base features
    feature1 = np.random.rand(num_rows) * 100.0                      # continuous
    feature2 = np.random.randint(10, 1000, size=num_rows).astype(float)  # integer-like continuous

    # categorical with controlled probabilities
    categories = np.random.choice(["A", "B", "C"], size=num_rows, p=[0.45, 0.35, 0.20])

    # 2) Create standardized signals (z-scores) so weights are meaningful
    z1 = (feature1 - feature1.mean()) / (feature1.std() + 1e-9)
    z2 = (feature2 - feature2.mean()) / (feature2.std() + 1e-9)

    # 3) Category effect (adds signal)
    cat_map = {"A": 0.6, "B": 0.0, "C": -0.6}
    cat_effect = np.array([cat_map[c] for c in categories])

    # 4) Linear combination -> probability via logistic sigmoid
    linear = 0.9 * z1 + 0.6 * z2 + cat_effect  # tuned weights for a clear signal
    prob = 1.0 / (1.0 + np.exp(-linear))

    # 5) Generate target with small label noise (flip some labels)
    target = (prob > 0.5).astype(int)
    noise_mask = np.random.rand(num_rows) < 0.05  # 5% label noise
    target[noise_mask] = 1 - target[noise_mask]

    # 6) Assemble DataFrame
    df = pd.DataFrame({
        "id": np.arange(num_rows),
        "feature1": feature1,
        "feature2": feature2,
        "category": categories,
        "target": target
    })

    # 7) Introduce realistic missingness (after target creation, so signal remains)
    df.loc[df.sample(frac=0.05, random_state=42).index, "feature1"] = np.nan
    df.loc[df.sample(frac=0.03, random_state=24).index, "category"] = np.nan

    # 8) Save CSV
    df.to_csv(output_path, index=False)

    # 9) Informational prints for quick sanity checks
    class_counts = df["target"].value_counts().to_dict()
    avg_prob = float(np.mean(prob))
    print(f"Generated {num_rows} rows and saved to {output_path}")
    print(f"Class distribution (target): {class_counts}")
    print(f"Average raw probability (pre-noise): {avg_prob:.3f}")
    print("First 5 rows (showing potential NaNs):")
    print(df.head())

    return df  # return for optional programmatic use


if __name__ == "__main__":
    prepare_data()
