# ChurnAI - Customer Retention Intelligence

ChurnAI is a local React + FastAPI application around the supplied Google Colab XGBoost artifact. It preserves the notebook's model input order, missingness flags, engineered behavioral features, one-hot encoding, SHAP explanations, and cost-aware prioritization assumptions.

## Current project layout

```text
backend/
  app/main.py             FastAPI API and ML integration
  requirements.txt
frontend/
  src/main.jsx            React application
  src/styles.css          responsive dark analytics UI
baseline_xgb_model.pkl    supplied trained model
X_train.csv               supplied model feature matrix
 test_set_with_predictions.csv  supplied evaluation/prediction artifact
E_Commerce_Dataset.xlsx.xlsx    supplied raw workbook
```

## Run locally

Create/install the backend environment:

```powershell
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.app.main:app --reload --port 8000
```

The VS Code workspace may create `.venv`; use `.venv\\Scripts\\python.exe -m uvicorn backend.app.main:app --reload --port 8000` when needed.

For the frontend, install Node.js 20+ so `npm` is available, then run:

```powershell
cd frontend
npm install
npm run dev
```

Open the Vite URL, normally `http://localhost:5173`.

## API

- `GET /api/health`
- `GET /api/dashboard`
- `POST /api/predict`
- `POST /api/predict/bulk`
- `POST /api/retention/optimize`
- `GET /api/model/health`

Single prediction requests use `{ "customer": { ... } }`. The supported raw numeric fields are defined by the notebook: `Tenure`, `CityTier`, `WarehouseToHome`, `HourSpendOnApp`, `NumberOfDeviceRegistered`, `SatisfactionScore`, `NumberOfAddress`, `Complain`, `OrderAmountHikeFromlastYear`, `CouponUsed`, `OrderCount`, `DaySinceLastOrder`, and `CashbackAmount`.

## Important modeling notes

- The app does not retrain the supplied model.
- `Estimated_CLV` is the notebook's transparent proxy, not contractual customer lifetime value.
- Retention action cost and success rates are the notebook's illustrative assumptions.
- Positive SHAP values indicate association with higher model-predicted churn, not causation.
- The notebook's drift experiment injects synthetic batch drift. The app labels drift as not monitored instead of presenting that experiment as live production drift detection.
- Customer IDs are unavailable in the model-ready artifacts, so the watchlist uses row positions until a raw dataset containing `CustomerID` is uploaded.

## Troubleshooting

If the API reports `model unavailable`, confirm `baseline_xgb_model.pkl` is in the project root and reinstall `xgboost` in the same Python environment used to start Uvicorn. If the browser reports backend unavailable, start FastAPI on port 8000 before starting Vite.

## Live Demo
- Website: https://your-frontend-url.netlify.app
- API: https://your-backend-url.onrender.com

## Local Development
- Frontend: http://localhost:5173
- Backend: http://localhost:8000
