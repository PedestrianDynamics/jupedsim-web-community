# IMO

Scenarios and notebooks implementing the IMO MSC.1/Circ.1533 evacuation
analysis guidelines.

## Status

In progress. Programmatic tests live in
[`tests/vv/test_imo.py`](../../tests/vv/test_imo.py).
Verification notebooks are being authored for the existing tests.

## Notebooks

- [IMO 11 — Congestion and flow on stairs](imo11_staircase.ipynb)
- [IMO 12 — Flow-density relation](imo12_flow_density.ipynb)

## Layout

- `scenario_files/` — exported scenario ZIPs.
- `scenario_builders/` — shared scenario and simulation functions.
- `imoNN_<topic>.ipynb` — executable verification notebooks.
