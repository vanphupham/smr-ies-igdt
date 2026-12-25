# smr-ies-igdt

This is the implementation for our paper: ["Multi-Objective Energy Management for an Integrated Energy System With Small Modular Reactors Considering Uncertainty"](https://doi.org/10.1155/er/1046502), published in International Journal of Energy Research.


## System

<p align="center"><img src="docs/figures/system.png" width="650" alt="SMR-integrated energy system"></p>


## Proposed framework

<p align="center"><img src="docs/figures/framework.png" width="700" alt="Bi-layer operation scheduling framework"></p>


## Setup

```bash
pip install -e ".[notebook,test]"
```

Python 3.10 or later and a full [Gurobi](https://www.gurobi.com) licence (free for academics) are required.


## Structure

```
.
├── data/
│   └── input_template.csv
├── docs/
│   └── data_requirements.md
├── notebooks/
│   └── SMR_IES.ipynb
├── src/smries/
│   ├── config.py
│   ├── data.py
│   ├── experiments.py
│   ├── igdt.py
│   ├── model.py
│   ├── moo.py
│   ├── plotting.py
│   └── smr.py
└── tests/
```


## How to run

The input data are not distributed. Save your own hourly data as `data/input.csv`, following [docs/data_requirements.md](docs/data_requirements.md).

Run all case studies in [notebooks/SMR_IES.ipynb](notebooks/SMR_IES.ipynb), or call the two layers directly:

```python
from smries import AUGMECON2, ForecastData, RiskAverseIGDT, SMRIESConfig

config = SMRIESConfig.paper_tables()
data = ForecastData.from_csv("data/input.csv")
```

### First layer: multi-objective optimization (AUGMECON2 and MTOPSIS)

```python
first = AUGMECON2(config, data, grid_points=7).solve()
print(first.best.objectives)
```

### Second layer: uncertainty-aware scheduling (IGDT)

```python
result = RiskAverseIGDT(config, data, first.best).solve(0.10)  # beta = 0.10
print(result.radius)
```


## Citation

If you find the code useful in your research, please consider citing:

```
@article{Phu2026SMRIES,
  title   = {Multi-Objective Energy Management for an Integrated Energy System With Small Modular Reactors Considering Uncertainty},
  author  = {Phu, Pham Van and Huy, Truong Hoang Bao and Le, Tien-Dat and Le, Tien Dung and Park, Seongkeun and Kim, Daehee},
  journal = {International Journal of Energy Research},
  volume  = {2026},
  pages   = {1046502},
  year    = {2026},
  doi     = {10.1155/er/1046502}
}
```
