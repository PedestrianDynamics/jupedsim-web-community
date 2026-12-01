# IMO

Scenarios and notebooks implementing the IMO MSC.1/Circ.1533 evacuation
analysis guidelines.

## Status

In progress. Programmatic tests live in
[`tests/vv/test_imo.py`](../../tests/vv/test_imo.py).
Notebooks are being authored for the existing verification tests.

## Notebooks

- [IMO 1 — Walking speed in a corridor](imo01_corridor_speed.ipynb)
- [IMO 2 — Walking speed up stairs](imo02_upstairs.ipynb)
- [IMO 3 — Walking speed down stairs](imo03_downstairs.ipynb)
- [IMO 4 — Exit flow rate](imo04_exit_flow.ipynb)
- [IMO 5 — Response time](imo05_response_time.ipynb)
- [IMO 6 — Rounding corners](imo06_rounding_corners.ipynb)
- [IMO 7 — Assignment of population demographics](imo07_population_demographics.ipynb)
- [IMO 8 — Counterflow](imo08_counterflow.ipynb)
- [IMO 9 — Exit-count sensitivity](imo09_exit_count.ipynb)
- [IMO 10 — Exit route allocation](imo10_route_allocation.ipynb)
- [IMO 11 — Congestion / flow on stairs](imo11_staircase.ipynb)
- [IMO 12 — Flow-density relation](imo12_flow_density.ipynb)

## Layout

- `scenario_files/` — exported scenario ZIPs.
- `scenario_builders/` — reusable scenario builders shared by notebooks
  and programmatic tests.
- `imoNN_<topic>.ipynb` — executable verification notebooks.
