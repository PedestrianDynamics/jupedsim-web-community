# IMO

Scenarios and notebooks implementing the IMO MSC.1/Circ.1533 evacuation
analysis guidelines.

## Status

In progress. Programmatic tests live in
[`tests/vv/test_imo.py`](../../tests/vv/test_imo.py).
Notebooks are being authored for the existing verification tests.

## Notebooks

- [IMO 7 — Assignment of population demographics](imo07_population_demographics.ipynb)

## Layout

- `scenario_files/` — exported scenario ZIPs.
- `scenario_builders/` — reusable scenario builders shared by notebooks
  and programmatic tests.
- `imoNN_<topic>.ipynb` — executable verification notebooks.