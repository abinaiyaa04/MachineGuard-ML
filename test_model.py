import pandas as pd
from src.model import fit_anomaly_model, feature_deviation


def test_anomaly_model_returns_flags_and_scores():
    frame = pd.DataFrame({"TP2":[1,1.1,.9,1,1.2,25]*20,"Oil_temperature":[40,41,39,40,42,90]*20})
    _, result, cols = fit_anomaly_model(frame, contamination=.1)
    assert "Anomaly Flag" in result and "Anomaly Score" in result
    assert set(cols) == {"TP2", "Oil_temperature"}
    assert result["Anomaly Score"].notna().all()


def test_feature_deviation_ranks_changed_channel():
    frame = pd.DataFrame({"TP2":[1,1,1,1,10],"TP3":[5,5,5,5,5]})
    ranked = feature_deviation(frame,["TP2","TP3"])
    assert ranked.index[0] == "TP2"


def test_model_rejects_too_small_sample():
    frame = pd.DataFrame({"TP2":range(20),"TP3":range(20,40)})
    try:
        fit_anomaly_model(frame)
    except ValueError as exc:
        assert "100" in str(exc)
    else:
        raise AssertionError("Expected small sample to be rejected")


def test_documented_event_windows_are_four_and_ordered():
    from src.data_utils import documented_events
    events = documented_events()
    assert len(events) == 4
    assert events["Start"].is_monotonic_increasing

