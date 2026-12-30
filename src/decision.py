"""Transparent decision-support helpers for the MetroPT-3 case study."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler


def compare_detectors(frame, contamination=0.03, random_state=42):
    """Compare two unsupervised detectors and a simple robust-IQR baseline.
    Outputs are anomaly flags, not fault probabilities or supervised accuracy.
    """
    x = frame.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    x = x.dropna(axis=1, how="all")
    x = x.loc[:, x.nunique(dropna=True) > 1]
    x = x.drop(columns=[c for c in x.columns if c.lower() in {"index", "id", "row_id"}], errors="ignore")
    if x.shape[1] == 0 or len(x) < 100:
        raise ValueError("At least 100 records and one usable numeric sensor channel are required.")
    x = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(x), columns=x.columns)
    x = x.sample(min(len(x), 12000), random_state=random_state).reset_index(drop=True)
    iso = make_pipeline(RobustScaler(), IsolationForest(n_estimators=120, contamination=contamination, random_state=random_state, n_jobs=-1))
    iso.fit(x)
    iso_flags = iso[-1].predict(iso[:-1].transform(x)) == -1
    lof = make_pipeline(RobustScaler(), LocalOutlierFactor(n_neighbors=min(35, max(5, len(x)//20)), contamination=contamination, novelty=True))
    lof.fit(x)
    lof_flags = lof.predict(x) == -1
    med = x.median()
    iqr = (x.quantile(.75)-x.quantile(.25)).replace(0, np.nan)
    robust = ((x-med).abs().div(iqr).fillna(0).max(axis=1) > 3.5).to_numpy()
    rows = []
    for name, flags in [("Isolation Forest", iso_flags), ("Local Outlier Factor", lof_flags), ("Robust IQR baseline", robust)]:
        rows.append({"Method":name, "Records reviewed":len(flags), "Unusual records flagged":int(flags.sum()), "Flag rate":float(flags.mean())})
    return pd.DataFrame(rows), {"Isolation Forest":iso_flags, "Local Outlier Factor":lof_flags, "Robust IQR baseline":robust}


def build_inspection_schedule(alert_frame, technician_hours=8, minutes_per_inspection=30):
    """Greedy review schedule; anomaly observations are grouped by day."""
    if alert_frame is None or alert_frame.empty:
        return pd.DataFrame(), {"capacity":0, "scheduled":0, "unscheduled":0}
    frame=alert_frame.copy()
    time_col=next((c for c in frame.columns if pd.api.types.is_datetime64_any_dtype(frame[c])), None)
    if time_col is None:
        return pd.DataFrame(), {"capacity":int(technician_hours*60/minutes_per_inspection), "scheduled":0, "unscheduled":0}
    frame["Inspection date"]=pd.to_datetime(frame[time_col], errors="coerce").dt.date
    frame=frame.dropna(subset=["Inspection date"])
    daily=frame.groupby("Inspection date").agg(Alerts=("Anomaly Flag","sum"), Peak_score=("Anomaly Score","max")).reset_index()
    daily=daily.sort_values(["Peak_score","Alerts"],ascending=False)
    capacity=max(0,int(technician_hours*60/max(1,minutes_per_inspection)))
    daily["Planned inspections"]=0
    remaining=capacity
    for i,row in daily.iterrows():
        take=min(int(row["Alerts"]),remaining)
        daily.loc[i,"Planned inspections"]=take
        remaining-=take
    daily["Unscheduled alerts"]=daily["Alerts"]-daily["Planned inspections"]
    return daily.sort_values("Inspection date"), {"capacity":capacity,"scheduled":int(daily["Planned inspections"].sum()),"unscheduled":int(daily["Unscheduled alerts"].sum())}
