# scikit-learn-playbook

![Playbook X: Scikit-Learn ML Pipeline — Runnable](https://img.shields.io/badge/Playbook%20X-Scikit--Learn%20ML%20Pipeline%20%E2%80%94%20Runnable-blue)

A compact, production-minded **Scikit-Learn machine-learning pipeline** for binary classification — fully runnable, CI-friendly, and designed for real-world engineering workflows.

This playbook demonstrates how modern ML teams build, train, evaluate, and deploy models using:
- Pandas for data handling  
- Scikit-Learn Pipelines and ColumnTransformers  
- Reproducible train / test splits  
- Model serialization with `joblib`  
- Automated verification via scripts and CI  

It is designed for:
**ML Engineers, Data Scientists, and AI Engineers** preparing for production systems, interviews, or client delivery.

---

## What This Playbook Delivers

By running this repository you get:

- A complete end-to-end ML pipeline  
- Clean feature preprocessing (numeric + categorical)  
- A trained classification model  
- Saved model artifact  
- Metrics report (accuracy, precision, recall, F1, ROC-AUC)  
- Reproducible verification files  
- CI-ready execution

This is exactly the kind of structure expected in **real MLOps and Gen-AI engineering roles**.

---

## Quick Start (5–10 minutes)

From the repository root:

```bash
pip install -r requirements.txt

python programs/01_prepare_data.py
python programs/02_train_model.py
python programs/03_evaluate_model.py
python programs/04_predict_example.py
````

After running:

* `data/` contains the generated dataset
* `models/` contains the trained model
* `outputs/` contains metrics and verification files

For the full walkthrough, see **`playbook.md`**.

---

## Automated Validation

To verify the pipeline end-to-end:

```bash
pytest tests/test_run_pipeline.py
```

This confirms:

* Data was generated
* The model trained
* Metrics were produced
* Outputs exist

This makes the repo suitable for CI, hiring managers, and client demos.

---

## Why This Exists

Most ML tutorials stop at `model.fit()`.

Real companies need:

* Reproducible pipelines
* Preprocessing that survives real data
* Models that can be saved, loaded, and validated
* Structures that can be automated

This playbook gives you that foundation in a compact, reusable form.

---

## Learn More

Full technical breakdown, step-by-step logic, and interview-grade explanations are in:

➡ **`playbook.md`**

---

## Commercial Use & Training

This repository is provided for learning, evaluation, and personal use.

If you want:

* Production-ready ML pipelines
* Team enablement or bootcamps
* POCs for clients
* Interview-grade ML engineering training
* Custom playbooks or generators

Contact **Software and Testing Training**
Direct message:
**[https://www.linkedin.com/in/inderpsingh/](https://www.linkedin.com/in/inderpsingh/)**

---

© 2026 Software and Testing Training — Inder P Singh

```

