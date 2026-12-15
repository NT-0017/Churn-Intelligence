<div align="center">

<img src="docs/images/hero-3d.png" alt="ChurnAI — Explainable, Adaptive, Cost-Aware churn prediction" width="100%"/>

# ChurnAI — Customer Retention Intelligence

**An Explainable and Adaptive Customer Churn Prediction Framework for Cost-Aware Retention Prioritization in E-commerce**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Netlify-00C7B7?style=for-the-badge&logo=netlify&logoColor=white)](https://churn-intelligence.netlify.app)
[![API](https://img.shields.io/badge/API-Railway-7B2CBF?style=for-the-badge&logo=railway&logoColor=white)](https://churn-intelligence-production.up.railway.app/docs)
[![Model](https://img.shields.io/badge/Model-XGBoost-189AB4?style=for-the-badge)](#results)
[![Explainability](https://img.shields.io/badge/Explainability-SHAP-BEF264?style=for-the-badge&labelColor=222)](#how-it-works)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-61DAFB?logo=react&logoColor=black)
![Vite](https://img.shields.io/badge/Vite-646CFF?logo=vite&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

[**Live demo**](https://churn-intelligence.netlify.app) ·
[**API docs**](https://churn-intelligence-production.up.railway.app/docs) ·
[**Notebook**](Customer_Churn.ipynb) ·
[**Run locally**](#run-locally)

</div>

---

## Table of contents

1. [Overview](#overview)
2. [Key features](#key-features)
3. [Screenshots](#screenshots)
4. [How it works](#how-it-works)
5. [Results](#results)
6. [Architecture](#architecture)
7. [Tech stack](#tech-stack)
8. [Project structure](#project-structure)
9. [Run locally](#run-locally)
10. [API reference](#api-reference)
11. [Uploading your own data](#uploading-your-own-data)
12. [Deployment](#deployment)
13. [Limitations and honest notes](#limitations-and-honest-notes)
14. [Roadmap](#roadmap)
15. [Author](#author)

---

## Overview

Most churn models stop at one number: *"this customer has a 78% chance of leaving."*
A retention team needs three more answers:

| Question | What ChurnAI does |
|---|---|
| **Who** is likely to leave? | XGBoost classifier with class-imbalance handling |
| **Why** are they likely to leave? | SHAP explanations, translated into plain-English suggested actions |
| **Who is worth spending money on?** | Cost-aware prioritization that maximizes expected saved value under a fixed budget |

The project also tests what happens when customer behaviour changes over time, using
drift detection (Kolmogorov–Smirnov test) and automatic retraining.

It ships as a **research notebook** (the experiments) and a **working web application**
(the product) built around the trained model.

**Dataset:** Kaggle *Ecommerce Customer Churn Analysis and Prediction* (by ankitverma2010) — 5,630 customers, 20 raw columns, about 17% churn.

---

## Key features

- **Single-customer prediction** with risk level, probability and the top 5 SHAP drivers
- **Recommended retention action** for each prediction, mapped from the strongest risk driver
- **Bulk upload** of a CSV or Excel file, with a downloadable predictions file
- **Portfolio dashboard** with risk distribution, probability histogram and probability-weighted value at risk
- **Cost-aware retention optimizer** that picks customers under a budget and reports expected saved value and ROI
- **Model health page** showing AUC, F1, precision and recall
- **Public REST API** with interactive Swagger docs

---

## Screenshots

<table>
<tr>
<td width="50%"><img src="docs/images/dashboard.png" alt="Dashboard"/><br/><sub><b>Dashboard</b> — risk distribution, value at risk, probability histogram</sub></td>
<td width="50%"><img src="docs/images/prediction.png" alt="Prediction"/><br/><sub><b>Prediction</b> — risk score, recommended action and SHAP signals</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/images/optimizer.png" alt="Retention optimizer"/><br/><sub><b>Retention optimizer</b> — budget-constrained campaign queue and ROI</sub></td>
<td width="50%"><img src="docs/images/customers.png" alt="Customer watchlist"/><br/><sub><b>Customer watchlist</b> — ranked by churn probability</sub></td>
</tr>
</table>

<details>
<summary><b>Model health page</b></summary>
<br/>
<img src="docs/images/model-health.png" alt="Model health"/>
</details>

---

## How it works

The research is organised in phases. Phases 1–5 are in [`Customer_Churn.ipynb`](Customer_Churn.ipynb); phase 6 (model comparison) was run in the extended project notebook.

| Phase | What happens | Why it matters |
|---|---|---|
| **1. Data preparation** | Missing-value flags, median imputation, one-hot encoding, engineered features (`Recency_Score`, `Frequency_Score`, `Engagement_per_Tenure`, `OrderGrowth`, `Complaint_Rate`, `Address_per_Device`) and an `Estimated_CLV` proxy | Raw columns become 43 model-ready features |
| **2. Baseline model** | XGBoost with `scale_pos_weight`, stratified train/test split and stratified K-fold cross-validation | Handles the roughly 17% churn imbalance without throwing data away |
| **3. Explainability** | `shap.TreeExplainer`, global and per-customer explanations, and an action map from risk driver to retention action | Turns a score into something a retention team can act on |
| **4. Cost-aware prioritization** | `expected_saved_value = churn_probability × success_rate × customer_value`, then `expected_net_value = expected_saved_value − action_cost`, ranked by value per dollar under a budget | Spends a limited budget on the customers where it pays back most |
| **5. Adaptive layer** | Sequential batches, simulated drift, KS-test detection and automatic retraining | Shows a static model degrading while an adaptive one recovers |
| **6. Model comparison** | XGBoost vs Explainable Boosting Machine vs TabNet with 5-fold cross-validation | Checks the model choice against a glass-box and a neural alternative |

### The cost-aware formula

```text
expected_saved_value = churn_probability × action_success_rate × estimated_CLV
expected_net_value   = expected_saved_value − action_cost
priority             = expected_net_value / action_cost      (value per dollar)
```

Customers are taken in priority order until the budget is spent. This is compared
against a naive "highest risk first" strategy with the same budget.

---

## Results

| Experiment | Result |
|---|---|
| XGBoost, single hold-out split | AUC **0.980–0.981**, F1 0.829, precision 0.754, recall 0.921 |
| XGBoost, 5-fold stratified CV | AUC **0.971 ± 0.007** |
| Explainable Boosting Machine, 5-fold CV | AUC **0.975 ± 0.012** |
| TabNet, 5-fold CV | AUC **0.963 ± 0.021** |
| Cost-aware vs highest-risk-first (same budget) | About **15–20% more net value** (20.7% in one run) |
| Drift experiment (synthetic) | Static model AUC drops **0.97 → 0.87**; adaptive model stays near **0.99** |

> The cost, success-rate and CLV values are **illustrative assumptions**, not measured business data.
> The drift experiment injects **synthetic** drift. See [limitations](#limitations-and-honest-notes).

---

## Architecture

```mermaid
flowchart LR
    U[User browser] -->|HTTPS| F[React + Vite frontend<br/>Netlify]
    F -->|REST /api/*| B[FastAPI backend<br/>Railway]
    B --> M[(baseline_xgb_model.pkl)]
    B --> D[(X_train.csv<br/>test_set_with_predictions.csv)]
    B --> S[SHAP TreeExplainer]
    B --> O[Cost-aware optimizer]
```

1. The frontend sends customer data to the API.
2. The backend rebuilds the notebook's feature engineering, so the model sees the same 43 features it was trained on.
3. XGBoost returns a probability, SHAP returns the drivers, and the optimizer ranks customers by value per dollar.

---

## Tech stack

| Layer | Tools |
|---|---|
| Modelling | XGBoost, scikit-learn, SHAP, pandas, NumPy, SciPy |
| Model comparison | `interpret` (EBM), `pytorch-tabnet` |
| Backend | FastAPI, Uvicorn, Pydantic, joblib |
| Frontend | React, Vite, lucide-react |
| Hosting | Netlify (frontend), Railway (backend) |

---

## Project structure

```text
Churn-Intelligence/
├── Customer_Churn.ipynb            # Research notebook (data prep → drift)
├── backend/
│   ├── app/main.py                 # FastAPI app: features, prediction, SHAP, optimizer
│   ├── requirements.txt
│   ├── Procfile                    # Railway start command
│   ├── baseline_xgb_model.pkl      # Trained model (copy used when deployed)
│   ├── X_train.csv                 # Training feature matrix (defines column order)
│   └── test_set_with_predictions.csv
├── frontend/
│   ├── src/main.jsx                # React application
│   ├── src/styles.css
│   └── package.json
├── docs/images/                    # README screenshots
├── baseline_xgb_model.pkl          # Original artifacts
├── X_train.csv
├── test_set_with_predictions.csv
└── E_Commerce_Dataset.xlsx.xlsx    # Raw dataset
```

---

## Run locally

**Requirements:** Python 3.10+ and Node.js 20+.

### 1. Backend

```powershell
git clone https://github.com/NT-0017/Churn-Intelligence.git
cd Churn-Intelligence

python -m pip install -r backend/requirements.txt
python -m uvicorn backend.app.main:app --reload --port 8000
```

Check it at <http://127.0.0.1:8000/api/health>. Swagger docs are at <http://127.0.0.1:8000/docs>.

### 2. Frontend (second terminal)

```powershell
cd Churn-Intelligence/frontend
npm install
npm run dev
```

Open <http://localhost:5173>. The frontend calls `http://localhost:8000` by default.
To point it at another backend, set `VITE_API_URL` before building:

```powershell
$env:VITE_API_URL = "https://your-backend-url"
npm run build
```

### Troubleshooting

| Problem | Fix |
|---|---|
| Dashboard says *No customer dataset loaded* | Make sure `test_set_with_predictions.csv` exists, then restart the backend (it loads once at startup) |
| `model_loaded: false` | Confirm `baseline_xgb_model.pkl` is present and `xgboost` is installed in the same Python environment |
| `Failed to fetch` in the browser | The backend is not running, or is on a different port |
| `Application Control policy has blocked this file` | A Windows policy is blocking the virtual-environment copy of `python.exe`. Use your system Python instead of a `.venv` |

---

## API reference

Base URL: `https://churn-intelligence-production.up.railway.app` · Interactive docs: [`/docs`](https://churn-intelligence-production.up.railway.app/docs)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service, model and dataset status |
| `GET` | `/api/model/health` | AUC, F1, precision, recall and drift disclosure |
| `GET` | `/api/dashboard` | Risk counts, histogram bins, value at risk, top customers |
| `POST` | `/api/predict` | Single-customer prediction with SHAP drivers and recommended action |
| `POST` | `/api/predict/bulk` | Upload CSV or Excel, returns a predictions CSV |
| `POST` | `/api/retention/optimize` | Budget-constrained customer selection |

**Example: predict one customer**

```bash
curl -X POST https://churn-intelligence-production.up.railway.app/api/predict \
  -H "Content-Type: application/json" \
  -d '{"customer": {
        "Tenure": 2, "CityTier": 1, "WarehouseToHome": 15, "HourSpendOnApp": 2,
        "NumberOfDeviceRegistered": 3, "SatisfactionScore": 2, "NumberOfAddress": 2,
        "Complain": 1, "OrderAmountHikeFromlastYear": 15, "CouponUsed": 1,
        "OrderCount": 2, "DaySinceLastOrder": 5, "CashbackAmount": 120,
        "PreferredLoginDevice": "Mobile Phone", "PreferredPaymentMode": "Debit Card",
        "Gender": "Male", "PreferedOrderCat": "Mobile", "MaritalStatus": "Single"
      }}'
```

```json
{
  "probability": 0.44,
  "risk": "MEDIUM",
  "recommended_action": "Prioritize resolving this customer's open complaint(s)",
  "drivers": [
    {"feature": "Complaint_Rate", "impact": 1.18, "direction": "higher risk"},
    {"feature": "SatisfactionScore", "impact": -0.69, "direction": "lower risk"}
  ]
}
```

**Example: optimize a budget**

```bash
curl -X POST https://churn-intelligence-production.up.railway.app/api/retention/optimize \
  -H "Content-Type: application/json" -d '{"budget": 4000}'
```

> The free backend may take a few seconds to wake up on the first request.

---

## Uploading your own data

The model was trained on one specific e-commerce schema, so the file you upload should use
**the same raw column names**:

| Type | Columns |
|---|---|
| Numeric | `Tenure`, `CityTier`, `WarehouseToHome`, `HourSpendOnApp`, `NumberOfDeviceRegistered`, `SatisfactionScore`, `NumberOfAddress`, `Complain`, `OrderAmountHikeFromlastYear`, `CouponUsed`, `OrderCount`, `DaySinceLastOrder`, `CashbackAmount` |
| Categorical | `PreferredLoginDevice`, `PreferredPaymentMode`, `Gender`, `PreferedOrderCat`, `MaritalStatus` |

Missing values are handled (a missing-value flag plus median imputation). A **missing column** is
filled with the training median for every row, so results for files that lack most of these
columns are not meaningful. Extra columns are ignored.

---

## Deployment

| Part | Service | Settings |
|---|---|---|
| Backend | [Railway](https://railway.com) | Root directory `backend`, start command `uvicorn app.main:app --host 0.0.0.0 --port $PORT` |
| Frontend | [Netlify](https://www.netlify.com) | Base directory `frontend`, build `npm run build`, publish `dist`, env var `VITE_API_URL` = backend URL |

The model and data files are duplicated inside `backend/` because Railway only uploads the
configured root directory.

---

## Limitations and honest notes

- **Single schema.** The model works on data shaped like the training dataset. It is not a general-purpose churn model for any business.
- **Illustrative economics.** Action costs, success rates and the `Estimated_CLV` proxy are assumptions made for the research, not measured values.
- **Synthetic drift.** The adaptive experiment injects artificial drift. The web app reports drift as *not monitored* rather than pretending to run live monitoring.
- **SHAP is association, not causation.** A driver raising predicted risk does not prove it causes churn.
- **Row-position IDs.** The model-ready files contain no `CustomerID`, so the watchlist numbers customers by row.
- **Open CORS.** The API allows requests from any origin so the hosted frontend can reach it. Restrict this if you handle real customer data.
- **Free-tier hosting.** The backend runs on limited free credit and may pause or sleep.
- **Evaluation caveat.** Cross-validated AUC (about 0.97) is the more cautious figure to quote than the single-split value.

---

## Roadmap

- [ ] Column-mapping step so users can match their own column names to the model's fields
- [ ] Warning banner when an upload is missing expected columns
- [ ] Train a fresh model from a user's own labelled data
- [ ] Real drift monitoring on uploaded batches
- [ ] Restrict CORS to the deployed frontend origin

---

## Author

**NT-0017** · [github.com/NT-0017](https://github.com/NT-0017)

If you use this work, please cite the repository and the dataset source.

<div align="center">
<sub>Built with XGBoost, SHAP, FastAPI and React</sub>
</div>
