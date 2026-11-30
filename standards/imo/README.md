# IMO

Scenarios and notebooks implementing the IMO MSC.1/Circ.1533 evacuation
analysis guidelines.

## Status

In progress. Programmatic tests live in
[`tests/vv/test_imo.py`](../../tests/vv/test_imo.py).
Verification notebooks are being authored for the existing tests.

## Notebooks

- [imo01_corridor_speed](imo01_corridor_speed.ipynb)
- [imo04_exit_flow](imo04_exit_flow.ipynb)
- [imo06_rounding_corners](imo06_rounding_corners.ipynb)

## Layout

- `scenario_files/` — exported scenario ZIPs.
- `scenario_builders/` — shared scenario definitions and simulation functions.
- `imoNN_<topic>.ipynb` — executable verification notebooks.
