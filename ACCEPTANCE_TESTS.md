# Acceptance test record

| ID | Scenario | Implementation / evidence | Source limitation |
|---|---|---|---|
| AT-01 | Maintenance resets vibration readings | Reset-boundary logic is not claimed as validated because MetroPT-3 does not provide a per-machine maintenance reset ledger or a dedicated vibration channel. | Requires an authorized workshop dataset with maintenance timestamps. |
| AT-02 | New machine has no failure history | UI and scope documentation state that MetroPT-3 is one historical compressor case and does not establish generalization to a new workshop machine. | No multi-machine identifiers or new-machine holdout. |
| AT-03 | Technician capacity reduced | Maintenance Planner recalculates daily review capacity and unscheduled anomaly observations when technician hours change. | This is a transparent planning simulation, not a validated fault-prevention policy. |

Run automated checks with `python -m pytest -q`. Do not report the above source-limited scenarios as fully validated physical-machine tests.
