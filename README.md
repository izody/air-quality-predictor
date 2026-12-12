# Smart Air Quality Level Predictor

Streamlit app for the FEHU Machine Learning course project. It estimates the EPA air quality
category (Good to Hazardous) from PM10, SO2, NO2, CO, O3, weather readings, station, wind
direction, month and hour, and shows health advice for the predicted category.

The model is a Random Forest trained on the UCI Beijing Multi-Site Air-Quality dataset
(test-year accuracy 73.3%, macro F1 0.738).

**Live app:** https://air-quality-predictor-fehu.streamlit.app

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface and preprocessing |
| `final_model.joblib` | Trained Random Forest (scikit-learn 1.9.1) |
| `scaler.joblib` | Min-max scaler fitted on the training period |
| `meta.json` | Feature order, scaled columns and class names |
| `smoke_test.py` | Quick check that the model loads and predicts |

Team: Ammar Ahmad Gamal Raslan, Abdelrahman Wael Anwar Mohamed, Belal Mohamed Sayed Mohamed,
Abdelrahman Walid Husein, Seif Eldein Mohamed Khaled.
