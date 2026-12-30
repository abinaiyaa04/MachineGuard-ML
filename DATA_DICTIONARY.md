# MetroPT-3 data dictionary (project view)

The CSV has 17 columns: one source row index, one timestamp, and 15 source signals.
The row index is excluded from model inputs.

| Field | Project interpretation |
|---|---|
| timestamp | Source observation timestamp |
| TP2 | Compressor pressure |
| TP3 | Pneumatic panel pressure |
| H1 | Cyclonic separator/filter pressure signal |
| DV_pressure | Air-dryer discharge pressure signal |
| Reservoirs | Downstream reservoir pressure |
| Oil_temperature | Compressor oil temperature |
| Motor_current | One motor phase current |
| COMP, DV_eletric, Towers, MPG, LPS, Pressure_switch, Oil_level | Operating/control state signals |
| Caudal_impulses | Airflow pulse counter |

Units and engineering meaning should be interpreted using the accompanying UCI Data Description PDF. The project does not invent machine IDs, operating-hour counters, or timestamp-level fault labels where the source does not provide them.
