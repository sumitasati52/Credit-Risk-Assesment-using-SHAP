# Explainable Credit Risk Assessment

Predicts the probability that a loan applicant will default, using a calibrated XGBoost model served by FastAPI with a simple web form. SHAP is used in the notebook to explain predictions.

## Results

Saved model on the held-out test set (6,305 applicants, 1,362 defaults), threshold **0.715**:

| ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 0.951 | 93.9% | 97.4% | 73.6% | 0.839 |

The threshold was selected using this test set (and an untuned XGBoost model), so the threshold-based scores may be optimistic.

![ROC and precision-recall curves](assets/roc_pr.png)

<img src="assets/confusion_matrix.png" width="480" alt="Confusion matrix">

### Model comparison (5-fold cross-validation on training data)

| Model | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.871 | 0.545 | 0.779 | 0.641 |
| XGBoost (before tuning) | 0.948 | 0.820 | 0.797 | 0.808 |

```mermaid
xychart-beta
    title "Cross-validated F1"
    x-axis ["Logistic Regression", "XGBoost"]
    y-axis "F1" 0 --> 1
    bar [0.641, 0.808]
```

## Training pipeline

```mermaid
flowchart TD
    A[Raw data: 32,581 rows] --> B[Clean: duplicates, invalid age and employment length]
    B --> C[31,522 rows]
    C --> D[Stratified 80/20 split]
    D --> E[Impute and one-hot encode]
    E --> F[Logistic Regression baseline]
    E --> G[XGBoost with class weighting]
    G --> H[Randomized search: 150 candidates, 5 folds]
    H --> I[Sigmoid calibration]
    I --> J[credit_risk_model.pkl]
    G --> K[best_threshold.pkl]
    G --> L[SHAP explanations]
```

## Application architecture

```mermaid
sequenceDiagram
    actor U as User
    participant W as Web form (static/)
    participant A as FastAPI (main.py)
    participant M as Model + threshold
    U->>W: Enter applicant and loan details
    W->>A: POST /predict (JSON)
    A->>A: Validate with Pydantic
    A->>M: predict_proba
    M-->>A: Default probability
    A-->>W: Probability, threshold, High or Low Risk
    W-->>U: Gauge and verdict
```

## Data

12 columns, with `loan_status` as the target (1 = default).

```mermaid
pie showData title Target balance (raw data)
    "Repaid" : 25473
    "Default" : 7108
```

<img src="assets/default_by_grade.png" width="560" alt="Default rate by loan grade">

## Explainability

These plots come from the notebook and explain the **untuned** XGBoost model, not the saved calibrated one. The API does not return SHAP values.

**Global: which features matter most**

<img src="assets/shap_summary.png" width="650" alt="SHAP summary plot">

**Local: why one applicant got their score**

<img src="assets/shap_waterfall.png" width="650" alt="SHAP waterfall plot">

**Calibration curve**

<img src="assets/calibration.png" width="550" alt="Calibration curve">

## Run locally

Python 3.12 is recommended.

```bash
git clone https://github.com/sumitasati52/Credit-Risk-Assesment-using-SHAP.git
cd Credit-Risk-Assesment-using-SHAP
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://127.0.0.1:8000 for the app, or http://127.0.0.1:8000/docs for the API docs.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/api` | API information |
| POST | `/predict` | Score an application |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "person_age": 28, "person_income": 55000, "person_home_ownership": "RENT",
  "person_emp_length": 4, "loan_intent": "PERSONAL", "loan_grade": "B",
  "loan_amnt": 10000, "loan_int_rate": 11.5, "loan_percent_income": 0.18,
  "cb_person_default_on_file": "N", "cb_person_cred_hist_length": 5
}'
```

## Project structure

```text
├── main.py                        # FastAPI app
├── static/                        # Web interface
├── Credit_risk.ipynb              # EDA, training, SHAP
├── credit_risk_dataset (1).csv    # Dataset
├── credit_risk_model.pkl          # Calibrated XGBoost pipeline
├── best_threshold.pkl             # Decision threshold
├── assets/                        # README charts
├── requirements.txt
└── runtime.txt
```

To rerun the notebook, change the dataset filename to `credit_risk_dataset (1).csv` (or rename the file) and also install `matplotlib`, `seaborn`, `scipy` and `shap`.

## Disclaimer

This is a learning project. Do not use it to make real lending decisions.
