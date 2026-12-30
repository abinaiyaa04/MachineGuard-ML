# MachineGuard — Workshop Machine Failure Forecaster (ML-10)

Streamlit decision-support prototype using the **real MetroPT-3 historical air-compressor dataset**.

## Important dataset truth
The data is real historical metro-train compressor telemetry from 2020, not live streaming and not workshop-machine telemetry. The UCI source reports four air-leak event windows but does not provide complete row-level fault labels. The app therefore reports unsupervised anomaly diagnostics and documented-event coverage, not validated failure probabilities or supervised accuracy.

## Quick start (Windows)
1. Extract this project ZIP.
2. Open PowerShell in `Workshop_Machine_Failure_Forecaster`.
3. Install: `python -m pip install -r requirements.txt`
4. Start: `python -m streamlit run app.py`
5. Open `http://localhost:8501`.

The supplied `data/raw/metropt3_source.zip` is bundled with this delivery. On first launch, the app verifies and extracts it. If you remove the archive (for example, to keep a GitHub repository under file-size limits), the app attempts to download the official UCI archive on first launch. You can also run `python setup_data.py` manually.

## Website sections
Dashboard; Machine Overview; Sensor Monitoring; Failure Prediction; Alert Center; Failure History; Model Performance; Explainable AI; Maintenance Planner; Reports & Settings.

## ML methods and workflow
- Primary anomaly detector: Isolation Forest.
- Comparison: Local Outlier Factor and a robust IQR baseline.
- Reproducible sampling, robust scaling and median imputation.
- Statistical feature-deviation explanations (not SHAP or causal explanations).
- Technician-hours inspection capacity simulation with scheduled and unscheduled alert counts.
- Local maintenance task tracker and CSV exports.

## Deployment
For Streamlit Community Cloud: push source code, requirements.txt, `.streamlit/config.toml`, `setup_data.py`, and application files to GitHub. Do **not** push `data/raw/metropt3_source.zip` because GitHub rejects individual files over 25 MB. The app attempts the verified UCI download on first launch if the dataset is absent. Set the main file to `app.py`.

For a generic Python host, use `Procfile` as a start-command reference. Confirm that the host permits the one-time ~208 MB dataset download and enough disk space.

## Tests
Run `python -m pytest -q`. Tests cover core model output, feature deviation, documented event ordering, detector comparison and technician-capacity scheduling.

## Data citation and licence
Davari, N., Veloso, B., Ribeiro, R., & Gama, J. (2021). *MetroPT-3 Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5VW3R. CC BY 4.0: https://creativecommons.org/licenses/by/4.0/

See `docs/PROJECT_SCOPE.md`, `docs/DATA_DICTIONARY.md`, and `docs/ACCEPTANCE_TESTS.md` for requirements mapping and limitations.
