# ML-10 scope and data limitations

## Project
Workshop Machine Failure Forecaster (MachineGuard), ML-10 educational prototype.

## Source data
MetroPT-3, UCI Machine Learning Repository, DOI: 10.24432/C5VW3R, CC BY 4.0.
The dataset contains 1,516,948 timestamped observations from a metro-train air production unit (2020), with 15 sensor/operating-state signals. It is real historical data, not live streaming and not workshop-machine data.

## Label and leakage limitations
The source documentation reports four operator-described air-leak windows, but does not supply complete row-level fault labels. These windows must not be treated as exhaustive ground truth. Therefore the application reports unsupervised anomaly diagnostics and event-window coverage, not supervised accuracy, precision, recall, calibrated failure probability, or guaranteed lead time.

## ML-10 mapping
- FR-01: documented event windows and explicit scope/at-risk limitations; no fabricated maintenance reset labels.
- FR-02: Isolation Forest, Local Outlier Factor and a robust IQR baseline are compared as unsupervised detectors.
- FR-03: timestamped sample and documented-event coverage are reported; no unsupported supervised metrics.
- FR-04: technician-hour capacity simulation schedules anomaly observations for human review and shows unscheduled counts.
- FR-05: alerts show relative review bands, anomaly score and statistical feature deviations, not calibrated confidence.
- NFR-01: no post-fault timestamp labels are used as predictive features; the data has incomplete event labels, so no pre-fault supervised claim is made.
- NFR-02: no guarantee of preventing physical failure.
- NFR-03: human review and local maintenance task tracking are provided; offline historical data is clearly labelled.

## Acceptance test evidence
The test suite covers core model behaviour and event-window definitions. Manual scenario checks for maintenance reset, new-machine applicability, and reduced technician capacity must be interpreted within the source-data limitations above. The MetroPT-3 source does not contain per-machine maintenance reset records or new-machine histories, so those scenarios are documented as decision-support limitations rather than falsely claimed as validated physical-machine tests.
