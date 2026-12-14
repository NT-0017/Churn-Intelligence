from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "baseline_xgb_model.pkl"
TRAIN_PATH = ROOT / "X_train.csv"
TEST_PATH = ROOT / "test_set_with_predictions.csv"
RAW_PATH = ROOT / "E_Commerce_Dataset.xlsx.xlsx"

MISSING_COLS = [
    "Tenure", "WarehouseToHome", "HourSpendOnApp",
    "OrderAmountHikeFromlastYear", "CouponUsed", "OrderCount",
    "DaySinceLastOrder",
]
CAT_COLS = [
    "PreferredLoginDevice", "PreferredPaymentMode", "Gender",
    "PreferedOrderCat", "MaritalStatus",
]
DROP_COLS = ["CustomerID", "Churn"]
ACTION_MAP = {
    "Engagement_per_Tenure": "Send a re-engagement push notification or app-usage incentive",
    "Complaint_Rate": "Prioritize resolving this customer's open complaint(s)",
    "Complain": "Follow up personally on their recent complaint",
    "Tenure": "Offer a loyalty/anniversary reward to reinforce retention",
    "SatisfactionScore": "Trigger a satisfaction-recovery offer",
    "DaySinceLastOrder": "Send a win-back discount to prompt a new order",
    "CashbackAmount": "Increase cashback/reward incentive on next order",
    "OrderCount": "Offer a bundle deal to increase order frequency",
    "WarehouseToHome": "Flag for delivery-time improvement or free express shipping",
    "Recency_Score": "Send a time-limited reminder offer",
    "CouponUsed": "Send a targeted coupon to encourage next purchase",
}
ACTION_COSTS = {
    "Prioritize resolving this customer's open complaint(s)": (15, 0.60),
    "Follow up personally on their recent complaint": (15, 0.60),
    "Send a re-engagement push notification or app-usage incentive": (2, 0.25),
    "Offer a loyalty/anniversary reward to reinforce retention": (10, 0.40),
    "Trigger a satisfaction-recovery offer": (12, 0.50),
    "Send a win-back discount to prompt a new order": (8, 0.35),
    "Increase cashback/reward incentive on next order": (10, 0.45),
    "Offer a bundle deal to increase order frequency": (8, 0.35),
    "Flag for delivery-time improvement or free express shipping": (10, 0.40),
    "Send a time-limited reminder offer": (2, 0.20),
    "Send a targeted coupon to encourage next purchase": (5, 0.30),
}
DEFAULT_COST = (5, 0.20)

app = FastAPI(title="ChurnAI API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])

model: Any = None
feature_columns: list[str] = []
train_features = pd.DataFrame()
test_predictions = pd.DataFrame()
raw_dataset = pd.DataFrame()


class PredictRequest(BaseModel):
    customer: dict[str, Any]


class OptimizeRequest(BaseModel):
    budget: float = Field(default=5000, ge=0)


def load_assets() -> None:
    global model, feature_columns, train_features, test_predictions, raw_dataset
    if not MODEL_PATH.exists() or not TRAIN_PATH.exists():
        return
    model = joblib.load(MODEL_PATH)
    train_features = pd.read_csv(TRAIN_PATH)
    feature_columns = list(train_features.columns)
    if TEST_PATH.exists():
        test_predictions = pd.read_csv(TEST_PATH)


def load_raw_dataset() -> pd.DataFrame:
    global raw_dataset
    if raw_dataset.empty and RAW_PATH.exists():
        raw_dataset = pd.read_excel(RAW_PATH, sheet_name="E Comm")
    return raw_dataset


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in MISSING_COLS:
        if col not in df:
            df[col] = np.nan
        df[f"{col}_was_missing"] = df[col].isna().astype(int)
        median = float(train_features[col].median()) if col in train_features else 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(median)
    numeric = ["Tenure", "DaySinceLastOrder", "OrderCount", "CouponUsed", "HourSpendOnApp", "OrderAmountHikeFromlastYear", "Complain", "NumberOfAddress", "NumberOfDeviceRegistered", "CashbackAmount"]
    for col in numeric:
        if col not in df:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(float(train_features[col].median()) if col in train_features else 0)
    df["Recency_Score"] = 1 / (1 + df["DaySinceLastOrder"])
    df["Frequency_Score"] = df["OrderCount"] + 0.5 * df["CouponUsed"]
    df["Engagement_per_Tenure"] = df["HourSpendOnApp"] / (df["Tenure"] + 1)
    df["OrderGrowth"] = df["OrderAmountHikeFromlastYear"] / 100.0
    df["Complaint_Rate"] = df["Complain"] / (df["Tenure"] + 1)
    df["Address_per_Device"] = df["NumberOfAddress"] / df["NumberOfDeviceRegistered"].replace(0, 1)
    monetary = df["CashbackAmount"] * (1 + df["OrderGrowth"])
    clv = monetary * df["Frequency_Score"].clip(lower=0.1) * (1 + np.log1p(df["Tenure"]))
    train_clv = train_features["Estimated_CLV"] if "Estimated_CLV" in train_features else pd.Series([0, 1000])
    raw_min, raw_max = float(train_clv.min()), float(train_clv.max())
    df["Estimated_CLV"] = ((clv - raw_min) / (raw_max - raw_min or 1)) * 1000
    for col in CAT_COLS:
        if col not in df:
            df[col] = ""
    df = pd.get_dummies(df, columns=CAT_COLS, drop_first=True)
    for col in feature_columns:
        if col not in df:
            df[col] = False if col.startswith(tuple(CAT_COLS)) else 0.0
    return df[feature_columns].astype(float)


def risk_level(probability: float) -> str:
    return "HIGH" if probability >= 0.65 else "MEDIUM" if probability >= 0.35 else "LOW"


def predict_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if model is None:
        raise HTTPException(503, "Model artifact is unavailable. Place baseline_xgb_model.pkl in the project root.")
    X = engineer(frame)
    probabilities = model.predict_proba(X)[:, 1]
    result = frame.copy()
    result["churn_probability"] = probabilities
    result["risk"] = [risk_level(float(p)) for p in probabilities]
    result["Estimated_CLV"] = X["Estimated_CLV"].values
    return result


def explain_row(X: pd.DataFrame, index: int, probability: float) -> list[dict[str, Any]]:
    try:
        import shap
        values = shap.TreeExplainer(model).shap_values(X.iloc[[index]])[0]
        ranked = np.argsort(np.abs(values))[::-1][:5]
        return [{"feature": X.columns[i], "impact": round(float(values[i]), 4), "value": round(float(X.iloc[index, i]), 4), "direction": "higher risk" if values[i] > 0 else "lower risk"} for i in ranked]
    except Exception:
        importances = getattr(model, "feature_importances_", np.zeros(len(X.columns)))
        ranked = np.argsort(importances)[::-1][:5]
        return [{"feature": X.columns[i], "impact": 0, "value": round(float(X.iloc[index, i]), 4), "direction": "model importance"} for i in ranked]


def serialise(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value):
        return None
    return value


@app.on_event("startup")
def startup() -> None:
    load_assets()


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "healthy" if model is not None else "degraded", "model_loaded": model is not None, "features": len(feature_columns), "dataset_loaded": RAW_PATH.exists() or not test_predictions.empty}


@app.get("/api/model/health")
def model_health() -> dict[str, Any]:
    metrics = {}
    if not test_predictions.empty and "Churn" in test_predictions and "Churn_Proba" in test_predictions:
        from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
        y = test_predictions["Churn"]
        p = test_predictions["Churn_Proba"]
        pred = (p >= 0.5).astype(int)
        metrics = {"auc": round(float(roc_auc_score(y, p)), 3), "f1": round(float(f1_score(y, pred)), 3), "precision": round(float(precision_score(y, pred)), 3), "recall": round(float(recall_score(y, pred)), 3)}
    return {"model": "XGBoost", "status": "healthy" if model is not None else "unavailable", "metrics": metrics, "feature_count": len(feature_columns), "drift": {"status": "not monitored", "note": "The notebook drift experiment uses synthetic batches and is not treated as live monitoring."}}


@app.get("/api/dashboard")
def dashboard() -> dict[str, Any]:
    if test_predictions.empty:
        return {"loaded": False, "message": "No customer dataset loaded"}
    p = test_predictions["Churn_Proba"]
    risks = pd.cut(p, [-math.inf, 0.35, 0.65, math.inf], labels=["LOW", "MEDIUM", "HIGH"])
    top = test_predictions.copy().sort_values("Churn_Proba", ascending=False).head(12)
    top_customers = []
    for index, row in top.iterrows():
        top_customers.append({
            "customer_id": int(index) + 1,
            "probability": float(row["Churn_Proba"]),
            "risk": risk_level(float(row["Churn_Proba"])),
            "clv": serialise(row.get("Estimated_CLV", 0)),
        })
    return {"loaded": True, "total": len(test_predictions), "average_probability": round(float(p.mean()), 4), "risk_counts": risks.value_counts().reindex(["LOW", "MEDIUM", "HIGH"], fill_value=0).astype(int).to_dict(), "value_at_risk": round(float(test_predictions.get("Estimated_CLV", pd.Series([0])).sum() * p.mean()), 2), "probability_bins": pd.cut(p, [0, .2, .4, .6, .8, 1], include_lowest=True).value_counts().sort_index().astype(int).tolist(), "top_customers": top_customers}


@app.post("/api/predict")
def predict(request: PredictRequest) -> dict[str, Any]:
    frame = pd.DataFrame([request.customer])
    result = predict_frame(frame)
    X = engineer(frame)
    probability = float(result.iloc[0]["churn_probability"])
    drivers = explain_row(X, 0, probability)
    positive = next((d["feature"] for d in drivers if d["impact"] > 0), drivers[0]["feature"] if drivers else "No dominant driver")
    action = ACTION_MAP.get(positive, f"Investigate {positive}")
    return {"probability": probability, "risk": risk_level(probability), "drivers": drivers, "recommended_action": action, "customer": {k: serialise(v) for k, v in request.customer.items()}}


@app.post("/api/predict/bulk")
async def predict_bulk(file: UploadFile = File(...)) -> StreamingResponse:
    global raw_dataset, test_predictions
    content = await file.read()
    try:
        frame = pd.read_excel(io.BytesIO(content)) if file.filename.lower().endswith((".xlsx", ".xls")) else pd.read_csv(io.BytesIO(content))
        result = predict_frame(frame)
        active_predictions = result.rename(columns={"churn_probability": "Churn_Proba"})
        test_predictions = active_predictions
        raw_dataset = frame
    except Exception as exc:
        raise HTTPException(400, f"Dataset could not be processed: {exc}") from exc
    output = io.StringIO()
    result.to_csv(output, index=False)
    output.seek(0)
    return StreamingResponse(iter([output.getvalue()]), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=churn_predictions.csv"})


@app.post("/api/retention/optimize")
def optimize(request: OptimizeRequest) -> dict[str, Any]:
    if test_predictions.empty:
        return {"selected": [], "summary": {"customers": 0, "budget_used": 0, "expected_saved": 0, "net_value": 0, "roi": 0}}
    df = test_predictions.copy()
    df["customer_id"] = df.index + 1
    df["action"] = df.apply(lambda row: ACTION_MAP.get("Complaint_Rate" if row.get("Complain", 0) else "Engagement_per_Tenure", "Review account"), axis=1)
    costs = df["action"].map(lambda a: ACTION_COSTS.get(a, DEFAULT_COST))
    df["action_cost"] = costs.map(lambda x: x[0])
    df["success_rate"] = costs.map(lambda x: x[1])
    df["expected_saved_value"] = df["Churn_Proba"] * df["success_rate"] * df.get("Estimated_CLV", 0)
    df["expected_net_value"] = df["expected_saved_value"] - df["action_cost"]
    df["value_per_dollar"] = df["expected_net_value"] / df["action_cost"].replace(0, np.nan)
    selected = df.sort_values("value_per_dollar", ascending=False).loc[lambda x: x["action_cost"].cumsum() <= request.budget]
    spent = float(selected["action_cost"].sum())
    saved = float(selected["expected_saved_value"].sum())
    return {"selected": [{k: serialise(v) for k, v in row.items() if k in ["customer_id", "Churn_Proba", "Estimated_CLV", "action_cost", "expected_saved_value", "expected_net_value", "action"]} for _, row in selected.head(100).iterrows()], "summary": {"customers": len(selected), "budget_used": spent, "expected_saved": saved, "net_value": saved - spent, "roi": saved / spent if spent else 0}}