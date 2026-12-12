import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
meta = json.load(open(HERE / "meta.json"))
model = joblib.load(HERE / "final_model.joblib")
scaler = joblib.load(HERE / "scaler.joblib")
FEATURES = meta["features_A"]
CLASSES = meta["classes"]

STATIONS = [c.replace("station_", "") for c in FEATURES if c.startswith("station_")]
WIND_DIRS = [c.replace("wd_", "") for c in FEATURES if c.startswith("wd_")]
SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
          6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}
COLORS = ["#00e400", "#ffff00", "#ff7e00", "#ff0000", "#8f3f97", "#7e0023"]
ADVICE = [
    "Air quality is satisfactory. Enjoy outdoor activities as usual.",
    "Air is acceptable. Unusually sensitive people should think about reducing long or heavy outdoor exertion.",
    "People with asthma, heart or lung disease, children and older adults should cut down long or heavy outdoor exertion.",
    "Everyone should reduce long or heavy outdoor exertion. Sensitive groups should avoid it and keep windows closed.",
    "Health alert: everyone should avoid long or heavy outdoor exertion. Sensitive groups should stay indoors and use an air purifier if available.",
    "Emergency conditions: everyone should stay indoors, keep windows closed and avoid all outdoor activity. Wear an N95 mask if you must go out.",
]


def build_row(values: dict) -> pd.DataFrame:
    row = pd.DataFrame(0.0, index=[0], columns=FEATURES)
    for col in meta["scale_cols"]:
        row[col] = values[col]
    row[meta["scale_cols"]] = scaler.transform(row[meta["scale_cols"]])
    row[f"station_{values['station']}"] = 1.0
    row[f"wd_{values['wd']}"] = 1.0
    row[f"season_{SEASON[int(values['month'])]}"] = 1.0
    return row


def predict(values: dict):
    row = build_row(values)
    label = int(model.predict(row.to_numpy(np.float32))[0])
    proba = model.predict_proba(row.to_numpy(np.float32))[0] if hasattr(model, "predict_proba") else None
    return label, proba


if __name__ == "__main__":
    st.set_page_config(page_title="Air Quality Level Predictor", page_icon="🌫️", layout="centered")
    st.title("Smart Air Quality Level Predictor")
    st.caption("Estimates the EPA air quality category from pollutant, weather and time readings. "
               "PM2.5 itself is not needed as an input.")

    with st.form("inputs"):
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Pollutants")
            pm10 = st.number_input("PM10 (µg/m³)", 0.0, 1000.0, 120.0)
            so2 = st.number_input("SO2 (µg/m³)", 0.0, 500.0, 10.0)
            no2 = st.number_input("NO2 (µg/m³)", 0.0, 300.0, 50.0)
            co = st.number_input("CO (µg/m³)", 0.0, 10000.0, 1200.0)
            o3 = st.number_input("O3 (µg/m³)", 0.0, 500.0, 40.0)
        with c2:
            st.subheader("Weather")
            temp = st.number_input("Temperature (°C)", -20.0, 45.0, 12.0)
            pres = st.number_input("Pressure (hPa)", 980.0, 1045.0, 1012.0)
            dewp = st.number_input("Dew point (°C)", -40.0, 30.0, 2.0)
            rain = st.number_input("Rain (mm)", 0.0, 80.0, 0.0)
            wspm = st.number_input("Wind speed (m/s)", 0.0, 15.0, 1.5)
        c3, c4, c5, c6 = st.columns(4)
        station = c3.selectbox("Station", STATIONS)
        wd = c4.selectbox("Wind direction", WIND_DIRS, index=WIND_DIRS.index("NE") if "NE" in WIND_DIRS else 0)
        month = c5.selectbox("Month", list(range(1, 13)), index=0)
        hour = c6.selectbox("Hour", list(range(24)), index=18)
        submitted = st.form_submit_button("Predict air quality")

    if submitted:
        values = {"PM10": pm10, "SO2": so2, "NO2": no2, "CO": co, "O3": o3, "TEMP": temp, "PRES": pres,
                  "DEWP": dewp, "RAIN": rain, "WSPM": wspm, "hour": hour, "month": month,
                  "station": station, "wd": wd}
        label, proba = predict(values)
        st.markdown(
            f"<div style='padding:18px;border-radius:10px;background:{COLORS[label]};"
            f"color:{'black' if label < 3 else 'white'};font-size:26px;font-weight:600;text-align:center'>"
            f"{CLASSES[label]}</div>", unsafe_allow_html=True)
        st.subheader("Health advice")
        st.write(ADVICE[label])
        if proba is not None:
            st.subheader("Model confidence")
            short = ["Good", "Moderate", "USG", "Unhealthy", "Very Unhealthy", "Hazardous"]
            st.bar_chart(pd.DataFrame({"class": [f"{i} {c}" for i, c in enumerate(short)], "probability": proba}),
                         x="class", y="probability")
