import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("app", Path(__file__).parent / "app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)

cases = {
    "typical winter evening": dict(PM10=120, SO2=10, NO2=50, CO=1200, O3=40, TEMP=12, PRES=1012, DEWP=2,
                                   RAIN=0, WSPM=1.5, hour=18, month=1, station="Dongsi", wd="NE"),
    "clean windy day": dict(PM10=20, SO2=10, NO2=15, CO=300, O3=40, TEMP=12, PRES=1012, DEWP=-15,
                            RAIN=0, WSPM=5, hour=18, month=1, station="Dongsi", wd="NE"),
    "heavy haze": dict(PM10=450, SO2=10, NO2=120, CO=4000, O3=40, TEMP=0, PRES=1012, DEWP=-2,
                       RAIN=0, WSPM=0.5, hour=18, month=1, station="Dongsi", wd="NE"),
}
for name, values in cases.items():
    label, proba = app.predict(values)
    assert 0 <= label < 6 and abs(sum(proba) - 1) < 1e-6
    print(f"{name}: {app.CLASSES[label]}")
print("smoke test passed")
