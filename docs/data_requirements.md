# Input data requirements

The time series used in the paper are not included. Its Section 4.1 gives the sources.

Provide one CSV file with a header, comma separators and a decimal point. Extra columns are ignored.

| Column | Unit | Description | Rules |
|---|---|---|---|
| `electricity_load_mw` | MW | Electricity demand | > 0 |
| `gas_load_m3` | m3 per hour | Gas demand, without the CHP consumption | > 0 |
| `heat_load_mw` | MW | Thermal demand | > 0 |
| `h2_load_kg` | kg per hour | Hydrogen demand | >= 0 |
| `electricity_price` | $/MWh | Electricity price, for buying and selling | >= 0 |
| `gas_price` | $/m3 | Gas purchase price. Not used when `GridConfig.flat_gas_price` is set, as in `SMRIESConfig.alternative()` | >= 0 |
| `pv_mw` | MW | Available PV output, after Eq. (12) | >= 0 |
| `wt_mw` | MW | Available wind turbine output, after Eq. (13) | >= 0 |
| `outdoor_temperature_c` | degC | Outdoor temperature, Eq. (48) | |
| `pmv` | - | Predicted mean vote, Eq. (48) | within the ISO 7730 range given in the paper |

- One row per hour, in chronological order, without gaps. The paper uses 24 rows (0:00 to 23:00).
- PV and wind are power outputs. Convert irradiance and wind speed beforehand.
- **The SMR output is not an input.** The model optimises it under Eqs. (1)-(8). The same holds for the CHP unit, the electrolyzer and the storage systems.
- All storage systems start and end at their maximum state of energy, Eq. (25).

`ForecastData.from_csv` checks the columns, missing values and signs. If the model is infeasible, check first whether the thermal demand can be met by the CHP unit, the electrolyzer and the thermal storage, and whether surplus electricity in the first hour can be sold.
