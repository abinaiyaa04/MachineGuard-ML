import pandas as pd
from src.decision import compare_detectors, build_inspection_schedule


def test_compare_detectors_returns_three_unsupervised_methods():
    frame = pd.DataFrame({"TP2": list(range(150)) + [500], "TP3": [x * 0.5 for x in range(151)]})
    table, flags = compare_detectors(frame, contamination=0.05)
    assert set(table["Method"]) == {"Isolation Forest", "Local Outlier Factor", "Robust IQR baseline"}
    assert all(len(v) == 151 for v in flags.values())


def test_inspection_schedule_recalculates_capacity():
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=6, freq="D"),
        "Anomaly Flag": [True] * 6,
        "Anomaly Score": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
    })
    schedule, totals = build_inspection_schedule(frame, technician_hours=1, minutes_per_inspection=30)
    assert totals["capacity"] == 2
    assert totals["scheduled"] == 2
    assert totals["unscheduled"] == 4
