import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


def fit_anomaly_model(frame, contamination=0.03, random_state=42):
    numeric = frame.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    numeric = numeric.dropna(axis=1, how="all")
    # Remove constant channels and source identifiers from the model.
    numeric = numeric.loc[:, numeric.nunique(dropna=True) > 1]
    numeric = numeric.drop(columns=[c for c in numeric.columns if c.lower() in {"index", "id", "row_id"}], errors="ignore")
    if numeric.empty:
        raise ValueError("No usable numeric sensor channels were found in this sample.")
    if len(numeric) < 100:
        raise ValueError("Select at least 100 records for anomaly detection.")
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", RobustScaler()),
        ("model", IsolationForest(n_estimators=160, contamination=float(contamination), random_state=random_state, n_jobs=-1)),
    ])
    pipe.fit(numeric)
    labels = pipe.predict(numeric)
    scores = -pipe.decision_function(numeric)
    result = frame.copy()
    result["Anomaly Flag"] = labels == -1
    result["Anomaly Score"] = scores
    return pipe, result, list(numeric.columns)


def feature_deviation(frame, columns):
    valid = [c for c in columns if c in frame.columns]
    x = frame[valid].select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    if x.empty:
        return pd.Series(dtype=float)
    med = x.median()
    spread = (x.quantile(.75) - x.quantile(.25))
    fallback = x.std(ddof=0)
    spread = spread.where(spread > 0, fallback).replace(0, np.nan)
    z = ((x - med) / spread).abs().replace([np.inf, -np.inf], np.nan)
    return z.mean().sort_values(ascending=False).fillna(0)
