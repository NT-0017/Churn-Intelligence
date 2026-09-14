# ChurnAI backend

Run from the project root after installing dependencies:

```powershell
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.app.main:app --reload --port 8000
```

The API uses the provided `baseline_xgb_model.pkl`, `X_train.csv`, `test_set_with_predictions.csv`, and `E_Commerce_Dataset.xlsx.xlsx`. It preserves the notebook's feature order and preprocessing contract. The notebook's drift experiment is synthetic and is labelled as such rather than exposed as live monitoring.
